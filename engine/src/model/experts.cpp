// quill: hybrid routed-expert storage (experts.h).
#include "model/experts.h"

#include "core/device.h"
#include "core/gguf.h"
#include "core/safetensors.h"
#include "kernels/moe/xq.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

namespace ingine::model {

ExpertBytes expert_bytes(ExpertFormat fmt) {
  ExpertBytes b;
  const std::size_t r13 = 2 * INTER, r2 = HIDDEN;
  if (fmt.ggml()) {  // planar ggml blocks (kernels/moe/xq.h), scales inside
    b.w13 = kernels::moe::matrix_bytes(fmt.w13, int(r13), HIDDEN);
    b.w2 = kernels::moe::matrix_bytes(fmt.w2, int(r2), INTER);
  } else if (fmt == ExpertFormat::NVFP4) {
    b.w13 = r13 * HIDDEN / 2, b.w13s = r13 * HIDDEN / 16;
    b.w2 = r2 * INTER / 2, b.w2s = r2 * INTER / 16;
  } else {
    b.w13 = r13 * HIDDEN, b.w13s = r13 * HIDDEN / 32;
    b.w2 = r2 * INTER, b.w2s = r2 * INTER / 32;
  }
  return b;
}

const std::byte* HostLayerExperts::expert_w13(int e) const { return w13 + std::size_t(e) * expert_bytes(fmt).w13; }
const std::byte* HostLayerExperts::expert_w13s(int e) const { return w13s + std::size_t(e) * expert_bytes(fmt).w13s; }
const std::byte* HostLayerExperts::expert_w2(int e) const { return w2 + std::size_t(e) * expert_bytes(fmt).w2; }
const std::byte* HostLayerExperts::expert_w2s(int e) const { return w2s + std::size_t(e) * expert_bytes(fmt).w2s; }

namespace {

std::vector<float> read_f32(const SafetensorsModel& m, const std::string& name) {
  const SafetensorsRef ref = m.at(name);
  const std::vector<std::byte> raw = m.read(name);
  std::vector<float> out(std::size_t(ref->numel()));
  if (ref->dtype == "F32") {
    std::memcpy(out.data(), raw.data(), out.size() * 4);
  } else if (ref->dtype == "BF16") {
    for (std::size_t i = 0; i < out.size(); ++i) {
      std::uint16_t b;
      std::memcpy(&b, raw.data() + 2 * i, 2);
      const std::uint32_t w = std::uint32_t(b) << 16;
      std::memcpy(&out[i], &w, 4);
    }
  } else {
    throw std::runtime_error("experts: " + name + " has unsupported dtype " + ref->dtype);
  }
  return out;
}


// ---- MXFP8 -> NVFP4 re-encoding (quill option): per expert matrix, factor f = amax / (6 * 448); per block of 16 the
// E4M3 block scale (in units of f) is chosen among the three E4M3 values around amax_block / 6 by squared error,
// codes are the nearest E2M1 values. Rows keep the checkpoint's NVFP4 layout (even element in the low nibble).
float e4m3_value(int b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  float v = e == 0 ? std::ldexp(float(m) / 8.f, -6) : std::ldexp(1.f + float(m) / 8.f, e - 7);
  if (e == 15 && m == 7) v = 0.f;
  return s ? -v : v;
}
int e4m3_nearest(float x) {  // non-negative x, saturating at 448
  static const std::vector<float> tab = [] {
    std::vector<float> t(127);
    for (int b = 0; b < 127; ++b) t[b] = e4m3_value(b);
    return t;
  }();
  auto it = std::lower_bound(tab.begin(), tab.end(), x);
  if (it == tab.end()) return 126;
  const int i = int(it - tab.begin());
  if (i > 0 && x - tab[i - 1] < tab[i] - x) return i - 1;
  return i;
}
constexpr float kE2M1v[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
inline int e2m1_nearest(float a) {  // |value| -> code 0..7
  int best = 0;
  float bd = std::fabs(a);
  for (int k = 1; k < 8; ++k) {
    const float d = std::fabs(a - kE2M1v[k]);
    if (d < bd) bd = d, best = k;
  }
  return best;
}
// rows x cols MXFP8 (codes [rows][cols], E8M0 [rows][cols/32]) -> NVFP4 codes [rows][cols/2], E4M3 [rows][cols/16]
float requant_matrix(const std::uint8_t* c8, const std::uint8_t* s8, int rows, int cols, std::uint8_t* c4, std::uint8_t* s4) {
  std::vector<float> x(std::size_t(rows) * cols);
  float amax = 0.f;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) {
      const int se = s8[std::size_t(r) * (cols / 32) + c / 32];
      const float sc = std::ldexp(1.f, se - 127);
      const float v = e4m3_value(c8[std::size_t(r) * cols + c]) * sc;
      x[std::size_t(r) * cols + c] = v;
      amax = std::max(amax, std::fabs(v));
    }
  const float f = amax > 0.f ? amax / (6.f * 448.f) : 1.f;
  for (int r = 0; r < rows; ++r)
    for (int b = 0; b < cols / 16; ++b) {
      const float* xb = &x[std::size_t(r) * cols + 16 * b];
      float bmax = 0.f;
      for (int j = 0; j < 16; ++j) bmax = std::max(bmax, std::fabs(xb[j]));
      const int c0 = e4m3_nearest(bmax / 6.f / f);
      int best_s = c0;
      float best_err = 1e30f;
      for (int cand = std::max(0, c0 - 1); cand <= std::min(126, c0 + 1); ++cand) {
        const float s = e4m3_value(cand) * f;
        if (s <= 0.f) continue;
        float err = 0.f;
        for (int j = 0; j < 16; ++j) {
          const float q = kE2M1v[e2m1_nearest(std::fabs(xb[j]) / s)] * s;
          const float d = std::fabs(xb[j]) - q;
          err += d * d;
        }
        if (err < best_err) best_err = err, best_s = cand;
      }
      const float s = e4m3_value(best_s) * f;
      s4[std::size_t(r) * (cols / 16) + b] = std::uint8_t(best_s);
      auto code = [&](float v) {
        if (s <= 0.f) return 0;
        const int k = e2m1_nearest(std::fabs(v) / s);
        return (v < 0.f && k) ? (k | 8) : k;
      };
      for (int j = 0; j < 16; j += 2)
        c4[std::size_t(r) * (cols / 2) + 8 * b + j / 2] = std::uint8_t(code(xb[j]) | (code(xb[j + 1]) << 4));
    }
  return f;
}

}  // namespace

void ExpertStore::load_host(const std::filesystem::path& model_dir, const std::array<ExpertFormat, LAYERS>& formats,
                            bool mxfp8_as_nvfp4) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::array<ExpertFormat, LAYERS> file_formats = formats;
  formats_ = formats;
  if (mxfp8_as_nvfp4) formats_.fill(ExpertFormat::NVFP4);
  const std::array<ExpertFormat, LAYERS>& target = formats_;
  host_bytes_ = 0;
  for (int l = 0; l < LAYERS; ++l) host_bytes_ += expert_bytes(target[l]).total() * EXPERTS;
  region_ = HostRegion(host_bytes_);
  const SafetensorsModel m(model_dir);
  std::byte* p = region_.data();
  struct Job {
    const SafetensorsFile* file;
    std::uint64_t offset, bytes;
    std::byte* dst;
  };
  std::vector<Job> jobs;
  std::vector<int> convert;  // layers re-encoded after the reads
  for (int l = 0; l < LAYERS; ++l) {
    HostLayerExperts& h = host_[l];
    h.fmt = target[l];
    if (file_formats[l] != target[l]) {  // MXFP8 in the file, NVFP4 in memory: filled by the conversion below
      const ExpertBytes eb = expert_bytes(h.fmt);
      h.w13 = p, p += eb.w13 * EXPERTS;
      h.w13s = p, p += eb.w13s * EXPERTS;
      h.w2 = p, p += eb.w2 * EXPERTS;
      h.w2s = p, p += eb.w2s * EXPERTS;
      convert.push_back(l);
      continue;
    }
    const ExpertBytes eb = expert_bytes(h.fmt);
    const std::string e = "model.llm.layers." + std::to_string(l) + ".mlp.experts.";
    std::byte** dsts[4] = {&h.w13, &h.w13s, &h.w2, &h.w2s};
    const char* names[4] = {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"};
    const std::size_t sizes[4] = {eb.w13, eb.w13s, eb.w2, eb.w2s};
    for (int i = 0; i < 4; ++i) {
      const SafetensorsRef ref = m.at(e + names[i]);
      if (ref->bytes != sizes[i] * EXPERTS)
        throw std::runtime_error("experts: " + e + names[i] + " has " + std::to_string(ref->bytes) + " bytes, expected " +
                                 std::to_string(sizes[i] * EXPERTS));
      *dsts[i] = p;
      // split into 64 MiB reads for the reader threads
      for (std::uint64_t off = 0; off < ref->bytes; off += (64ull << 20)) {
        const std::uint64_t n = std::min<std::uint64_t>(64ull << 20, ref->bytes - off);
        jobs.push_back({ref.file, ref->offset + off, n, p + off});
      }
      p += ref->bytes;
    }
    if (h.fmt == ExpertFormat::NVFP4) {
      for (const char* w : {"w13", "w2"}) {
        const std::vector<float> amax = read_f32(m, e + w + "_weight_amax");
        const std::vector<float> den = read_f32(m, e + w + "_weight_outer_scale_denominator");
        auto& f = std::string(w) == "w13" ? h.f13 : h.f2;
        for (int i = 0; i < EXPERTS; ++i) f[i] = amax[i] / den[den.size() == 1 ? 0 : i];
      }
    } else {
      h.f13.fill(1.f), h.f2.fill(1.f);
    }
  }
  // parallel positional reads straight into the region
  std::atomic<std::size_t> next{0};
  std::vector<std::thread> th;
  for (int t = 0; t < 6; ++t)
    th.emplace_back([&] {
      for (std::size_t j; (j = next.fetch_add(1)) < jobs.size();) jobs[j].file->read_range(jobs[j].offset, jobs[j].bytes, jobs[j].dst);
    });
  for (auto& t : th) t.join();
  // MXFP8 -> NVFP4, one layer at a time (its MXFP8 tensors read into a temporary buffer), experts in parallel
  for (int l : convert) {
    HostLayerExperts& h = host_[l];
    const std::string e = "model.llm.layers." + std::to_string(l) + ".mlp.experts.";
    const std::vector<std::byte> w13 = m.read(e + "w13_weight"), w13s = m.read(e + "w13_weight_scale");
    const std::vector<std::byte> w2 = m.read(e + "w2_weight"), w2s = m.read(e + "w2_weight_scale");
    const ExpertBytes src = expert_bytes(ExpertFormat::MXFP8), dst = expert_bytes(ExpertFormat::NVFP4);
    std::atomic<int> nx{0};
    std::vector<std::thread> ct;
    auto u8 = [](const std::vector<std::byte>& v, std::size_t off) {
      return reinterpret_cast<const std::uint8_t*>(v.data()) + off;
    };
    for (int t = 0; t < 7; ++t)
      ct.emplace_back([&] {
        for (int x; (x = nx.fetch_add(1)) < EXPERTS;) {
          h.f13[x] = requant_matrix(u8(w13, x * src.w13), u8(w13s, x * src.w13s), 2 * INTER, HIDDEN,
                                    reinterpret_cast<std::uint8_t*>(h.w13 + x * dst.w13),
                                    reinterpret_cast<std::uint8_t*>(h.w13s + x * dst.w13s));
          h.f2[x] = requant_matrix(u8(w2, x * src.w2), u8(w2s, x * src.w2s), HIDDEN, INTER,
                                   reinterpret_cast<std::uint8_t*>(h.w2 + x * dst.w2),
                                   reinterpret_cast<std::uint8_t*>(h.w2s + x * dst.w2s));
        }
      });
    for (auto& t : ct) t.join();
  }
  if (!convert.empty()) spdlog::info("experts: {} MXFP8 layers re-encoded as NVFP4", convert.size());
  const double read_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const bool pinned = region_.register_with_cuda();
  spdlog::info("experts: {:.2f} GiB in host memory ({:.1f} s read, {} in {:.1f} s)", host_bytes_ / double(1ull << 30),
               read_s, pinned ? "pinned" : "NOT pinned", region_.register_seconds());
}

// quill GSQ-RCO: the GGUF's expert tensors, one (layer, matrix) at a time: raw ggml rows of expert e are
// [rows][cols / QB blocks]; each expert is repacked into planes (w13 rows interleaved: gate i -> 2i, up i -> 2i + 1).
void ExpertStore::load_host_gguf(const GgufFile& gguf, const std::array<ExpertFormat, LAYERS>& formats) {
  namespace xm = kernels::moe;
  const auto t0 = std::chrono::steady_clock::now();
  formats_ = formats;
  host_bytes_ = 0;
  for (int l = 0; l < LAYERS; ++l) {
    if (!formats_[l].ggml()) throw std::runtime_error("experts: GGUF layers need ggml formats");
    host_bytes_ += expert_bytes(formats_[l]).total() * EXPERTS;
  }
  region_ = HostRegion(host_bytes_);
  std::byte* p = region_.data();
  struct Job {
    const GgufTensor* t;
    xm::XType x;
    int rows, cols, expert;
    bool w13;
    std::byte* dst;
  };
  std::vector<Job> jobs;
  for (int l = 0; l < LAYERS; ++l) {
    HostLayerExperts& h = host_[l];
    h.fmt = formats_[l];
    h.f13.fill(1.f), h.f2.fill(1.f);
    const ExpertBytes eb = expert_bytes(h.fmt);
    const std::string b = "blk." + std::to_string(l) + ".";
    const GgufTensor& up = gguf.at(b + "ffn_gate_up_exps.weight");
    const GgufTensor& down = gguf.at(b + "ffn_down_exps.weight");
    if (up.ne.size() != 3 || up.ne[0] != HIDDEN || up.ne[1] != 2 * INTER || up.ne[2] != EXPERTS || up.bytes != eb.w13 * EXPERTS)
      throw std::runtime_error("experts: " + up.name + " does not have the expected shape / size");
    if (down.ne.size() != 3 || down.ne[0] != INTER || down.ne[1] != HIDDEN || down.ne[2] != EXPERTS ||
        down.bytes != eb.w2 * EXPERTS)
      throw std::runtime_error("experts: " + down.name + " does not have the expected shape / size");
    h.w13 = p, p += eb.w13 * EXPERTS;
    h.w2 = p, p += eb.w2 * EXPERTS;
    h.w13s = h.w2s = nullptr;
    for (int e = 0; e < EXPERTS; ++e) {
      jobs.push_back({&up, h.fmt.w13, 2 * INTER, HIDDEN, e, true, h.w13 + std::size_t(e) * eb.w13});
      jobs.push_back({&down, h.fmt.w2, HIDDEN, INTER, e, false, h.w2 + std::size_t(e) * eb.w2});
    }
  }
  std::atomic<std::size_t> next{0};
  std::vector<std::thread> th;
  for (int t = 0; t < 8; ++t)
    th.emplace_back([&] {
      std::vector<std::uint8_t> raw;
      for (std::size_t j; (j = next.fetch_add(1)) < jobs.size();) {
        const Job& jb = jobs[j];
        const std::size_t mb = xm::matrix_bytes(jb.x, jb.rows, jb.cols);
        raw.resize(mb);
        gguf.read_range(jb.t->offset + std::size_t(jb.expert) * mb, mb, raw.data());
        auto* out = reinterpret_cast<std::uint8_t*>(jb.dst);
        if (jb.w13) {
          const int I = jb.rows / 2;
          xm::repack_planar(jb.x, raw.data(), jb.rows, jb.cols, out, [I](int r) { return r % 2 ? I + r / 2 : r / 2; });
        } else {
          xm::repack_planar(jb.x, raw.data(), jb.rows, jb.cols, out, [](int r) { return r; });
        }
      }
    });
  for (auto& t : th) t.join();
  const double read_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const bool pinned = region_.register_with_cuda();
  spdlog::info("experts: {:.2f} GiB of GGUF experts in host memory ({:.1f} s read + repack, {} in {:.1f} s)",
               host_bytes_ / double(1ull << 30), read_s, pinned ? "pinned" : "NOT pinned", region_.register_seconds());
}

std::vector<ExpertStore::Pair> ExpertStore::default_priority(const std::array<ExpertFormat, LAYERS>& formats) {
  std::vector<Pair> out;
  // loop layers (three visits per token) first, MXFP8 after the others, then the rest by layer
  for (int pass = 0; pass < 4; ++pass)
    for (int l = 0; l < LAYERS; ++l) {
      const bool loop = is_loop_layer(l), mx = formats[l] == ExpertFormat::MXFP8;
      const int cls = loop ? (mx ? 1 : 0) : (mx ? 3 : 2);
      if (cls != pass) continue;
      for (int e = 0; e < EXPERTS; ++e) out.push_back({l, e});
    }
  return out;
}

namespace {
constexpr std::size_t kSlotAlign = 256;
std::size_t record_bytes(ExpertFormat f) { return (expert_bytes(f).total() + kSlotAlign - 1) / kSlotAlign * kSlotAlign; }
}  // namespace

// Slot directory over [region, region + bytes): the staging slots (largest record) at the top, below them one
// record per expert in priority order going down while room is left (a record that does not fit is skipped: a
// smaller format's may). Ids are then assigned in address order.
void ExpertStore::layout(char* region, std::size_t bytes, std::size_t kv_max, int staging, std::vector<Pair> priority,
                         cudaStream_t stream) {
  if (priority.empty()) priority = default_priority(formats_);
  region_base_ = region;
  region_bytes_ = bytes;
  staging_ = staging;
  std::size_t max_rec = 0;
  for (int l = 0; l < LAYERS; ++l) max_rec = std::max(max_rec, record_bytes(formats_[l]));
  const std::size_t top = bytes / kSlotAlign * kSlotAlign;
  if (std::size_t(staging) * max_rec > top) throw std::runtime_error("experts: the region cannot hold the staging slots");
  const std::size_t stage_lo = top - std::size_t(staging) * max_rec;
  if (stage_lo < kv_max)
    throw std::runtime_error("experts: the shared region cannot hold the KV cache of max_ctx and the staging slots");
  struct Placed {
    Pair pr;
    std::size_t off, size;
  };
  std::vector<Placed> placed;
  std::size_t cur = stage_lo;
  for (const Pair& pr : priority) {
    const std::size_t r = record_bytes(formats_[pr.layer]);
    if (r > cur) continue;
    cur -= r;
    placed.push_back({pr, cur, r});
  }
  std::reverse(placed.begin(), placed.end());  // ascending addresses
  const int n = int(placed.size());
  slot_off_.assign(std::size_t(n + staging), 0);
  slot_size_.assign(slot_off_.size(), 0);
  slot_key_.assign(slot_off_.size(), -1);
  owners_.assign(slot_off_.size(), -1);
  for (auto& row : host_map_) row.fill(-1);
  for (int s = 0; s < n; ++s) {
    slot_off_[std::size_t(s)] = placed[std::size_t(s)].off, slot_size_[std::size_t(s)] = placed[std::size_t(s)].size;
    slot_key_[std::size_t(s)] = formats_[placed[std::size_t(s)].pr.layer].key();
  }
  for (int k = 0; k < staging; ++k)
    slot_off_[std::size_t(n + k)] = stage_lo + std::size_t(k) * max_rec, slot_size_[std::size_t(n + k)] = max_rec;
  const std::size_t ns = std::max<std::size_t>(slot_off_.size(), 1);
  std::vector<unsigned long long> ptrs(ns, 0);
  for (std::size_t s = 0; s < slot_off_.size(); ++s) ptrs[s] = reinterpret_cast<unsigned long long>(region + slot_off_[s]);
  slot_ptr_ = DeviceBuffer(ns * sizeof(unsigned long long));
  CUDA_CHECK(cudaMemcpy(slot_ptr_.p, ptrs.data(), ns * sizeof(unsigned long long), cudaMemcpyHostToDevice));
  f13_ = DeviceBuffer(ns * 4), f2_ = DeviceBuffer(ns * 4);
  f13_.fill(0), f2_.fill(0);
  if (!ring_) CUDA_CHECK(cudaMallocHost(&ring_, 4096 * sizeof(std::int32_t)));
  slot_map_ = DeviceBuffer(sizeof(std::int32_t) * LAYERS * EXPERTS);
  for (int s = 0; s < n; ++s) {
    const Pair& pr = placed[std::size_t(s)].pr;
    host_map_[pr.layer][pr.expert] = s;
    owners_[std::size_t(s)] = pr.layer * EXPERTS + pr.expert;
    upload(pr.layer, pr.expert, s, stream);
  }
  CUDA_CHECK(cudaMemcpyAsync(slot_map_.p, host_map_.data(), slot_map_.bytes, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::size_t used = 0;
  for (int s = 0; s < n; ++s) used += slot_size_[std::size_t(s)];
  spdlog::info("experts: {} resident on the GPU ({:.2f} GiB of {:.2f} GiB, {} staging slots of {:.2f} MiB), {} on the CPU",
               n, used / double(1ull << 30), bytes / double(1ull << 30), staging, max_rec / 1048576.0,
               LAYERS * EXPERTS - n);
}

void ExpertStore::build_pools(std::size_t budget_bytes, int staging, std::vector<Pair> priority, cudaStream_t stream) {
  shared_ = false;
  own_region_ = DeviceBuffer(std::max<std::size_t>(budget_bytes, kSlotAlign));
  layout(static_cast<char*>(own_region_.p), budget_bytes, 0, staging, std::move(priority), stream);
}

void ExpertStore::build_pools_shared(char* region, std::size_t bytes, std::size_t kv_max, int staging,
                                     std::vector<Pair> priority, cudaStream_t stream) {
  shared_ = true;
  layout(region, bytes, kv_max, staging, std::move(priority), stream);
  spdlog::info("experts: shared KV/expert region {:.2f} GiB, KV up to {:.2f} GiB", bytes / double(1ull << 30),
               kv_max / double(1ull << 30));
}

int ExpertStore::first_usable(std::size_t front_bytes) const {
  if (!shared_) return 0;
  // slot offsets ascend with the id
  const auto it = std::lower_bound(slot_off_.begin(), slot_off_.end(), front_bytes);
  return int(it - slot_off_.begin());
}

int ExpertStore::evict_below(std::size_t front_bytes, cudaStream_t stream) {
  if (!shared_) return 0;
  const int first = std::min(first_usable(front_bytes), slots());
  int n = 0;
  for (int s = 0; s < first; ++s) {
    const int o = owners_[std::size_t(s)];
    if (o >= 0) set_slot(o / EXPERTS, o % EXPERTS, -1, stream), ++n;
  }
  return n;
}

// the per-expert NVFP4 factors as pinned sources: a 4-byte copy from pageable memory makes cudaMemcpyAsync
// synchronous and costs driver memory per copy
const float* ExpertStore::pinned_factors(int l, int e) {
  if (!fac_) {
    CUDA_CHECK(cudaMallocHost(&fac_, sizeof(float) * 2 * LAYERS * EXPERTS));
    for (int ll = 0; ll < LAYERS; ++ll)
      for (int ee = 0; ee < EXPERTS; ++ee) {
        fac_[(ll * EXPERTS + ee) * 2] = host_[ll].f13[ee];
        fac_[(ll * EXPERTS + ee) * 2 + 1] = host_[ll].f2[ee];
      }
  }
  return fac_ + (l * EXPERTS + e) * 2;
}

const float* ExpertStore::pinned_factors_device(int l) {
  float* h = const_cast<float*>(pinned_factors(l, 0));
  void* d = nullptr;
  if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) return nullptr;
  return static_cast<const float*>(d);
}

void ExpertStore::upload(int l, int e, int slot, cudaStream_t stream, bool factors) const {
  const HostLayerExperts& h = host_[l];
  const ExpertBytes eb = expert_bytes(h.fmt);
  if (eb.total() > slot_size_[std::size_t(slot)])
    throw std::logic_error("experts: slot too small for layer " + std::to_string(l));
  char* d = slot_addr(slot);
  CUDA_CHECK(cudaMemcpyAsync(d, h.expert_w13(e), eb.w13, cudaMemcpyHostToDevice, stream));
  if (eb.w13s) CUDA_CHECK(cudaMemcpyAsync(d + eb.off13s(), h.expert_w13s(e), eb.w13s, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d + eb.off2(), h.expert_w2(e), eb.w2, cudaMemcpyHostToDevice, stream));
  if (eb.w2s) CUDA_CHECK(cudaMemcpyAsync(d + eb.off2s(), h.expert_w2s(e), eb.w2s, cudaMemcpyHostToDevice, stream));
  if (factors && h.fmt == ExpertFormat::NVFP4) {
    const float* fac = const_cast<ExpertStore*>(this)->pinned_factors(l, e);
    CUDA_CHECK(cudaMemcpyAsync(f13() + slot, fac, 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(f2() + slot, fac + 1, 4, cudaMemcpyHostToDevice, stream));
  }
}

ExpertStore::~ExpertStore() {
  if (ring_) cudaFreeHost(ring_);
  if (fac_) cudaFreeHost(fac_);
}

void ExpertStore::set_slot(int l, int e, int slot, cudaStream_t stream) {
  const int old = host_map_[l][e];
  if (old >= 0 && owners_[std::size_t(old)] == l * EXPERTS + e) owners_[std::size_t(old)] = -1;
  host_map_[l][e] = slot;
  if (slot >= 0) owners_[std::size_t(slot)] = l * EXPERTS + e;
  std::int32_t* src = ring_ + ring_pos_;
  ring_pos_ = (ring_pos_ + 1) & 4095;
  *src = slot;
  CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int32_t*>(slot_map_.p) + l * EXPERTS + e, src, sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
}

int ExpertStore::resident_count(int l) const {
  int n = 0;
  for (int e = 0; e < EXPERTS; ++e) n += host_map_[l][e] >= 0;
  return n;
}

int ExpertStore::resident_total() const {
  int n = 0;
  for (int l = 0; l < LAYERS; ++l) n += resident_count(l);
  return n;
}

std::size_t ExpertStore::device_bytes() const {
  return slot_map_.bytes + slot_ptr_.bytes + f13_.bytes + f2_.bytes + own_region_.bytes;
}

}  // namespace ingine::model
