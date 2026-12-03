// quill: checkpoint tensors from safetensors or a GSQ-RCO GGUF (weight_source.h).
#include "model/weight_source.h"

#include "core/gguf.h"
#include "core/safetensors.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <mutex>
#include <thread>

namespace ingine::model {
namespace {

bool starts(const std::string& s, const char* p, std::size_t* rest = nullptr) {
  const std::size_t n = std::strlen(p);
  if (s.compare(0, n, p) != 0) return false;
  if (rest) *rest = n;
  return true;
}

float bf16_to_f(std::uint16_t b) {
  const std::uint32_t w = std::uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}
std::uint16_t f_to_bf16(float f) {  // round to nearest even (torch .to(bfloat16))
  std::uint32_t w;
  std::memcpy(&w, &f, 4);
  if ((w & 0x7fffffffu) > 0x7f800000u) return std::uint16_t((w >> 16) | 0x40);
  return std::uint16_t((w + 0x7fffu + ((w >> 16) & 1u)) >> 16);
}

}  // namespace

std::string gguf_name(const std::string& n, int* transform) {
  if (transform) *transform = 0;
  if (n == "model.llm.embed.weight") return "token_embd.weight";
  if (n == "model.llm.embed_norm.weight") return "token_embd_norm.weight";
  if (n == "model.llm.norm.weight") return "output_norm.weight";
  if (n == "model.llm.unembed.weight") return "output.weight";
  if (n == "model.llm.attn_res.output_query") return "output_res_query.weight";
  std::size_t k;
  if (starts(n, "model.llm.attn_res.attn_queries.", &k))  // attn_queries.i feeds block i + 1
    return "blk." + std::to_string(std::stoi(n.substr(k)) + 1) + ".attn_res_query.weight";
  if (starts(n, "model.llm.attn_res.mlp_queries.", &k)) return "blk." + n.substr(k) + ".ffn_res_query.weight";
  if (!starts(n, "model.llm.layers.", &k)) return {};
  const std::size_t dot = n.find('.', k);
  if (dot == std::string::npos) return {};
  const std::string b = "blk." + n.substr(k, dot - k) + ".";
  const std::string s = n.substr(dot + 1);
  static const std::pair<const char*, const char*> table[] = {
      {"q_input_norm.weight", "attn_q_inp_norm.weight"},
      {"k_input_norm.weight", "attn_k_inp_norm.weight"},
      {"v_input_norm.weight", "attn_v_inp_norm.weight"},
      {"attn_norm.weight", "attn_norm.weight"},
      {"mlp_norm.weight", "ffn_norm.weight"},
      {"attn.wq_du.weight", "attn_q.weight"},
      {"attn.gate_attn.weight", "attn_gate.weight"},
      {"attn.wr_du.weight", "attn_rel.weight"},
      {"attn.attn_sink_proj.weight", "attn_sink_proj.weight"},
      {"attn.wk_dv.weight", "attn_k.weight"},
      {"attn.wv_dv.weight", "attn_v.weight"},
      {"attn.k_sconv.weight_proj", "attn_k_conv_proj.weight"},
      {"attn.v_sconv.weight_proj", "attn_v_conv_proj.weight"},
      {"attn.wo_ud.weight", "attn_output.weight"},
      {"attn.q_l2_clip.scale", "attn_q_clip.weight"},
      {"attn.rel_l2_clip.scale", "attn_rel_clip.weight"},
      {"attn.k_sconv.weight", "attn_k_conv.weight"},
      {"attn.v_sconv.weight", "attn_v_conv.weight"},
      {"attn_sconv.weight", "attn_post_conv.weight"},
      {"mlp_sconv.weight", "ffn_post_conv.weight"},
      {"mlp.gate.weight", "ffn_gate_inp.weight"},
      {"mlp.gate.bias", "exp_probs_b.bias"},
      {"mlp.experts.w13_weight", "ffn_gate_up_exps.weight"},
      {"mlp.experts.w2_weight", "ffn_down_exps.weight"},
  };
  for (const auto& [ck, gg] : table)
    if (s == ck) return b + gg;
  if (s == "attn.rel_logits_proj.proj") {
    if (transform) *transform = 1;
    return b + "attn_rel_bias.weight";
  }
  if (s == "attn.k_sconv.static_w" || s == "attn.v_sconv.static_w") {
    if (transform) *transform = 2;
    return b + (s[5] == 'k' ? "attn_k_conv.weight" : "attn_v_conv.weight");
  }
  if (starts(s, "controllers.", &k)) {  // controllers.<attn|k|v|mlp>.<down|forget|gain>_weight
    const std::size_t d2 = s.find('.', k);
    const std::string who = s.substr(k, d2 - k), what = s.substr(d2 + 1);
    const std::string g = who == "attn" ? "q" : who == "mlp" ? "ffn" : who;
    const std::size_t us = what.find("_weight");
    if (us == std::string::npos) return {};
    return b + "loop_" + g + "_ctrl_" + what.substr(0, us) + ".weight";
  }
  return {};
}

WeightSource::WeightSource(const std::filesystem::path& model_dir) : st_(std::make_unique<SafetensorsModel>(model_dir)) {}
WeightSource::WeightSource(std::shared_ptr<const GgufFile> gguf) : gguf_(std::move(gguf)) {}
WeightSource::~WeightSource() = default;

bool WeightSource::contains(const std::string& name) const {
  if (st_) return st_->contains(name);
  const std::string g = gguf_name(name);
  return !g.empty() && gguf_->find(g) != nullptr;
}

std::int64_t WeightSource::numel(const std::string& name) const {
  if (st_) return st_->at(name)->numel();
  const std::string g = gguf_name(name);
  if (g.empty()) throw std::runtime_error("weights: no GGUF tensor for " + name);
  return gguf_->at(g).numel();
}

std::vector<float> WeightSource::f32(const std::string& name) const {
  if (st_) {
    const SafetensorsRef ref = st_->at(name);
    const std::vector<std::byte> raw = st_->read(name);
    const std::size_t n = std::size_t(ref->numel());
    std::vector<float> out(n);
    if (ref->dtype == "F32") {
      std::memcpy(out.data(), raw.data(), n * 4);
    } else if (ref->dtype == "BF16") {
      for (std::size_t i = 0; i < n; ++i) {
        std::uint16_t b;
        std::memcpy(&b, raw.data() + 2 * i, 2);
        out[i] = bf16_to_f(b);
      }
    } else {
      throw std::runtime_error("weights: " + name + " has unsupported dtype " + ref->dtype);
    }
    return out;
  }
  int tr = 0;
  const std::string g = gguf_name(name, &tr);
  if (g.empty()) throw std::runtime_error("weights: no GGUF tensor for " + name);
  const GgufTensor& t = gguf_->at(g);
  std::vector<float> v = gguf_->read_f32(t);
  if (tr == 0) return v;
  if (t.ne.size() != 2) throw std::runtime_error("weights: " + g + ": expected a matrix");
  const std::int64_t c = t.ne[0], r = t.ne[1];  // stored [r][c]
  std::vector<float> out(v.size());
  if (tr == 1) {  // stored as the checkpoint's transpose: out [c][r]
    for (std::int64_t i = 0; i < r; ++i)
      for (std::int64_t j = 0; j < c; ++j) out[std::size_t(j * r + i)] = v[std::size_t(i * c + j)];
  } else {  // stored flip(0).T of the checkpoint's [c][r]: out[k][i] = v[i][c - 1 - k]
    for (std::int64_t k = 0; k < c; ++k)
      for (std::int64_t i = 0; i < r; ++i) out[std::size_t(k * r + i)] = v[std::size_t(i * c + (c - 1 - k))];
  }
  return out;
}

std::vector<std::uint16_t> WeightSource::bf16_rows(const std::string& name, std::int64_t rows, std::int64_t cols) const {
  std::vector<std::uint16_t> out(std::size_t(rows * cols));
  if (st_) {
    const SafetensorsRef ref = st_->at(name);
    if (ref->dtype != "BF16" || ref->numel() < rows * cols || ref->numel() % cols)
      throw std::runtime_error("weights: " + name + " must be BF16 [*, " + std::to_string(cols) + "]");
    ref.file->read_range(ref->offset, std::uint64_t(rows * cols) * 2, out.data());
    return out;
  }
  int tr = 0;
  const std::string g = gguf_name(name, &tr);
  if (g.empty() || tr) throw std::runtime_error("weights: no GGUF matrix for " + name);
  const GgufTensor& t = gguf_->at(g);
  if (t.ne[0] != cols || t.rows() < rows)
    throw std::runtime_error("weights: " + g + " is not a [" + std::to_string(rows) + ", " + std::to_string(cols) + "] matrix");
  const std::size_t rb = ggml::row_bytes(t.type, cols);
  if (t.type == ggml::Type::BF16) {
    gguf_->read_range(t.offset, std::uint64_t(rows) * rb, out.data());
    return out;
  }
  // dequantise in row blocks over a few threads
  const int nt = int(std::clamp<std::int64_t>(rows / 4096, 1, 8));
  std::vector<std::thread> th;
  std::exception_ptr err;
  std::mutex mu;
  for (int w = 0; w < nt; ++w)
    th.emplace_back([&, w] {
      try {
        const std::int64_t r0 = rows * w / nt, r1 = rows * (w + 1) / nt;
        std::vector<std::uint8_t> raw(std::size_t(r1 - r0) * rb);
        gguf_->read_range(t.offset + std::uint64_t(r0) * rb, raw.size(), raw.data());
        std::vector<float> f(static_cast<std::size_t>(cols));
        for (std::int64_t r = r0; r < r1; ++r) {
          ggml::dequant_row(t.type, raw.data() + std::size_t(r - r0) * rb, f.data(), cols);
          std::uint16_t* o = out.data() + std::size_t(r) * std::size_t(cols);
          for (std::int64_t c = 0; c < cols; ++c) o[c] = f_to_bf16(f[std::size_t(c)]);
        }
      } catch (...) {
        std::lock_guard<std::mutex> lk(mu);
        err = std::current_exception();
      }
    });
  for (auto& x : th) x.join();
  if (err) std::rethrow_exception(err);
  return out;
}

}  // namespace ingine::model
