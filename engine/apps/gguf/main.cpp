// quill-gguf: GGUF inspection and expert-format checks.
//   quill-gguf info <file.gguf>          tensor table summary
//   quill-gguf check-host <file.gguf>    planar repack + host chunk decode == ggml dequantisation (every expert type)
//   quill-gguf check-gpu <file.gguf>     moe_up / moe_down on real experts of every layer vs the host reference
#include "core/arena.h"
#include "core/device.h"
#include "core/gguf.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/xq.h"
#include "kernels/moe/xq_host.h"
#include "model/cpu_tier.h"

#include <chrono>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <random>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace moe = ingine::kernels::moe;
using ingine::GgufFile;
using ingine::GgufTensor;
namespace ggml = ingine::ggml;

namespace {

const char* ggml_name_of(moe::XType x) {
  switch (x) {
    case moe::XType::IQ1_S: return "IQ1_S";
    case moe::XType::IQ2_XXS: return "IQ2_XXS";
    case moe::XType::IQ2_XS: return "IQ2_XS";
    case moe::XType::IQ2_S: return "IQ2_S";
    case moe::XType::IQ3_XXS: return "IQ3_XXS";
    case moe::XType::IQ3_S: return "IQ3_S";
    case moe::XType::IQ4_NL: return "IQ4_NL";
    case moe::XType::Q2_0: return "Q2_0";
    default: return "?";
  }
}

bool xtype_of(ggml::Type t, moe::XType& x) {
  switch (t) {
    case ggml::Type::IQ1_S: x = moe::XType::IQ1_S; return true;
    case ggml::Type::IQ2_XXS: x = moe::XType::IQ2_XXS; return true;
    case ggml::Type::IQ2_XS: x = moe::XType::IQ2_XS; return true;
    case ggml::Type::IQ2_S: x = moe::XType::IQ2_S; return true;
    case ggml::Type::IQ3_XXS: x = moe::XType::IQ3_XXS; return true;
    case ggml::Type::IQ3_S: x = moe::XType::IQ3_S; return true;
    case ggml::Type::IQ4_NL: x = moe::XType::IQ4_NL; return true;
    case ggml::Type::Q2_0: x = moe::XType::Q2_0; return true;
    default: return false;
  }
}

int info(const GgufFile& g) {
  std::printf("GGUF v%u, %zu tensors, arch %s\n", g.version(), g.tensors().size(),
              g.string("general.architecture").value_or("?").c_str());
  std::map<std::string, std::pair<int, double>> by_type;
  for (const GgufTensor& t : g.tensors()) {
    auto& e = by_type[ggml::name(t.type)];
    e.first++, e.second += double(t.bytes);
  }
  for (const auto& [n, e] : by_type) std::printf("  %-8s %4d tensors %8.3f GB\n", n.c_str(), e.first, e.second / 1e9);
  return 0;
}

// For every layer's expert tensors: a few experts, all rows of the first, planar repack (w13 interleaved as the
// engine stores it), then every chunk decoded from the planes against ggml's dequantisation of the raw row.
int check_host(const GgufFile& g) {
  int bad = 0;
  for (int l = 0;; ++l) {
    const GgufTensor* up = g.find("blk." + std::to_string(l) + ".ffn_gate_up_exps.weight");
    const GgufTensor* down = g.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
    if (!up || !down) break;
    for (const GgufTensor* t : {up, down}) {
      moe::XType x;
      if (!xtype_of(t->type, x)) {
        std::printf("layer %d %s: type %s is not an expert x-type\n", l, t->name.c_str(), ggml::name(t->type));
        ++bad;
        continue;
      }
      const int cols = int(t->ne[0]), rows = int(t->ne[1]), experts = int(t->ne[2]);
      const bool w13 = t == up;
      const std::size_t rb = ggml::row_bytes(t->type, cols), eb = rb * std::size_t(rows);
      if (moe::matrix_bytes(x, rows, cols) != eb) {
        std::printf("layer %d: matrix_bytes mismatch\n", l);
        ++bad;
        continue;
      }
      std::vector<std::uint8_t> raw(eb), planar(eb);
      std::vector<float> ref(static_cast<std::size_t>(cols)), got(32);
      double max_err = 0, max_abs = 0;
      for (int e : {0, 1, experts / 2, experts - 1}) {
        g.read_range(t->offset + std::size_t(e) * eb, eb, raw.data());
        const int I = rows / 2;
        auto src = [&](int r) { return w13 ? (r % 2 ? I + r / 2 : r / 2) : r; };
        moe::repack_planar(x, raw.data(), rows, cols, planar.data(), src);
        for (int r = 0; r < rows; r += (e == 0 ? 1 : 7)) {
          ggml::dequant_row(t->type, raw.data() + std::size_t(src(r)) * rb, ref.data(), cols);
          for (int c = 0; c < cols / 32; ++c) {
            moe::xq_host::decode_chunk(x, planar.data(), rows, cols, r, c, got.data());
            for (int k = 0; k < 32; ++k) {
              const double a = ref[std::size_t(32 * c + k)], b = got[std::size_t(k)];
              max_err = std::max(max_err, std::fabs(a - b));
              max_abs = std::max(max_abs, std::fabs(a));
            }
          }
        }
      }
      const bool ok = max_err == 0.0;
      if (!ok) ++bad;
      std::printf("layer %2d %-4s %-8s max|ref| %.4g  max err %.3g  %s\n", l, w13 ? "w13" : "w2", ggml::name(t->type),
                  max_abs, max_err, ok ? "ok" : "MISMATCH");
    }
  }
  std::printf(bad ? "FAILED (%d)\n" : "all exact\n", bad);
  return bad ? 1 : 0;
}

float bf16r(float v) {
  std::uint32_t w;
  std::memcpy(&w, &v, 4);
  w = (w + 0x7fffu + ((w >> 16) & 1u)) & 0xffff0000u;
  float r;
  std::memcpy(&r, &w, 4);
  return r;
}
std::uint16_t bf16_bits(float v) {
  const float r = bf16r(v);
  std::uint32_t w;
  std::memcpy(&w, &r, 4);
  return std::uint16_t(w >> 16);
}
float bits_to_f(std::uint16_t b) {
  const std::uint32_t w = std::uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

// Per layer: experts 0..NE-1 repacked and uploaded as per-array pools, M = 1, 3, 8 tokens with random routing among
// them; act (moe_up) and out (moe_down, zero conv weights: out = bf16(sum_k w_k y_k) / sqrt(5)) against FP64 sums of
// the BF16-rounded host-decoded weights.
int check_gpu(const GgufFile& g) {
  constexpr int H = 2304, I = 1152, NE = 8, TOPK = 8;
  std::mt19937 rng(1234);
  std::normal_distribution<float> nd(0.f, 1.f);
  int bad = 0;
  for (int l = 0;; ++l) {
    const GgufTensor* up = g.find("blk." + std::to_string(l) + ".ffn_gate_up_exps.weight");
    const GgufTensor* down = g.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
    if (!up || !down) break;
    moe::XType t13, t2;
    if (!xtype_of(up->type, t13) || !xtype_of(down->type, t2)) return 1;
    const std::size_t mb13 = moe::matrix_bytes(t13, 2 * I, H), mb2 = moe::matrix_bytes(t2, H, I);
    std::vector<std::uint8_t> p13(mb13 * NE), p2(mb2 * NE), raw(std::max(mb13, mb2));
    for (int e = 0; e < NE; ++e) {
      g.read_range(up->offset + std::size_t(e) * mb13, mb13, raw.data());
      moe::repack_planar(t13, raw.data(), 2 * I, H, p13.data() + e * mb13, [&](int r) { return r % 2 ? I + r / 2 : r / 2; });
      g.read_range(down->offset + std::size_t(e) * mb2, mb2, raw.data());
      moe::repack_planar(t2, raw.data(), H, I, p2.data() + e * mb2, [](int r) { return r; });
    }
    // host weights, BF16-rounded as the kernels decode them
    std::vector<float> w13(std::size_t(NE) * 2 * I * H), w2(std::size_t(NE) * H * I);
    for (int e = 0; e < NE; ++e) {
      for (int r = 0; r < 2 * I; ++r)
        for (int c = 0; c < H / 32; ++c)
          moe::xq_host::decode_chunk(t13, p13.data() + e * mb13, 2 * I, H, r, c, &w13[(std::size_t(e) * 2 * I + r) * H + 32 * c]);
      for (int r = 0; r < H; ++r)
        for (int c = 0; c < I / 32; ++c)
          moe::xq_host::decode_chunk(t2, p2.data() + e * mb2, H, I, r, c, &w2[(std::size_t(e) * H + r) * I + 32 * c]);
    }
    for (float& v : w13) v = bf16r(v);
    for (float& v : w2) v = bf16r(v);
    for (int M : {1, 3, 8}) {
      std::vector<std::uint16_t> x(std::size_t(M) * H);
      for (auto& v : x) v = bf16_bits(nd(rng) * 0.5f);
      std::vector<int> idx(std::size_t(M) * TOPK);
      std::vector<float> wts(std::size_t(M) * TOPK);
      for (int m = 0; m < M; ++m) {
        std::vector<int> perm(NE);
        for (int e = 0; e < NE; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int k = 0; k < TOPK; ++k) idx[m * TOPK + k] = perm[k], wts[m * TOPK + k] = 0.25f + 0.1f * k;
      }
      ingine::DeviceBuffer dx(x.size() * 2), didx(idx.size() * 4), dw(wts.size() * 4), d13(p13.size()), d2(p2.size()),
          dact(std::size_t(M) * TOPK * I * 2), dconv(std::size_t(H) * 4 * 4), dstate(std::size_t(3) * H * 4),
          dout(std::size_t(M) * H * 4);
      CUDA_CHECK(cudaMemcpy(dx.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(didx.p, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dw.p, wts.data(), wts.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d13.p, p13.data(), p13.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d2.p, p2.data(), p2.size(), cudaMemcpyHostToDevice));
      dconv.fill(0), dstate.fill(0);
      static const bool use_q8 = std::getenv("QUILL_CHECK_Q8") != nullptr;  // the int8 tensor-core kernels
      if (use_q8) {
        ingine::DeviceBuffer xq(std::size_t(M) * H), xs(std::size_t(M) * H / 32 * 4), aq(std::size_t(M) * TOPK * I),
            as(std::size_t(M) * TOPK * I / 32 * 4);
        moe::quant_rows(static_cast<const __nv_bfloat16*>(dx.p), M, H, static_cast<std::int8_t*>(xq.p), static_cast<float*>(xs.p), nullptr);
        moe::moe_up_q8(static_cast<const std::int8_t*>(xq.p), static_cast<const float*>(xs.p), M, static_cast<const int*>(didx.p),
                       d13.p, t13, static_cast<__nv_bfloat16*>(dact.p), nullptr);
        moe::quant_rows(static_cast<const __nv_bfloat16*>(dact.p), M * TOPK, I, static_cast<std::int8_t*>(aq.p),
                        static_cast<float*>(as.p), nullptr);
        moe::moe_down_q8(static_cast<const std::int8_t*>(aq.p), static_cast<const float*>(as.p), M, static_cast<const int*>(didx.p),
                         static_cast<const float*>(dw.p), d2.p, t2, static_cast<const float*>(dconv.p),
                         static_cast<float*>(dstate.p), static_cast<float*>(dout.p), nullptr, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
      } else {
      moe::moe_up(static_cast<const __nv_bfloat16*>(dx.p), M, static_cast<const int*>(didx.p), d13.p, nullptr, nullptr, t13,
                  static_cast<__nv_bfloat16*>(dact.p), false, nullptr);
      moe::moe_down(static_cast<const __nv_bfloat16*>(dact.p), M, static_cast<const int*>(didx.p),
                    static_cast<const float*>(dw.p), d2.p, nullptr, nullptr, t2, static_cast<const float*>(dconv.p),
                    static_cast<float*>(dstate.p), static_cast<float*>(dout.p), nullptr, false, nullptr);
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<std::uint16_t> act(std::size_t(M) * TOPK * I);
      std::vector<float> out(std::size_t(M) * H);
      CUDA_CHECK(cudaMemcpy(act.data(), dact.p, act.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(out.data(), dout.p, out.size() * 4, cudaMemcpyDeviceToHost));
      double act_err = 0, act_ref = 0, out_err = 0, out_ref = 0;
      int act_off = 0;
      for (int m = 0; m < M; ++m)
        for (int k = 0; k < TOPK; ++k) {
          const int e = idx[m * TOPK + k];
          for (int i = 0; i < I; ++i) {
            double gs = 0, us = 0;
            const float* wg = &w13[(std::size_t(e) * 2 * I + 2 * i) * H];
            for (int c = 0; c < H; ++c) {
              const double xv = bits_to_f(x[std::size_t(m) * H + c]);
              gs += double(wg[c]) * xv, us += double(wg[H + c]) * xv;
            }
            const float gt = bf16r(float(gs)), u = bf16r(float(us));
            const float a = bf16r(std::tanh(gt / 4.f) * 4.f * (1.f / (1.f + std::exp(-gt))) * (std::tanh(u / 25.f) * 25.f));
            const std::size_t o = (std::size_t(m) * TOPK + k) * I + i;
            const float gv = bits_to_f(act[o]);
            act_err = std::max(act_err, double(std::fabs(gv - a))), act_ref = std::max(act_ref, double(std::fabs(a)));
            if (std::fabs(gv - a) > 0.02 * std::fabs(a) + 1e-3) ++act_off;
          }
        }
      for (int m = 0; m < M; ++m)
        for (int r = 0; r < H; ++r) {
          double s = 0;
          for (int k = 0; k < TOPK; ++k) {
            const int e = idx[m * TOPK + k];
            const float* wr = &w2[(std::size_t(e) * H + r) * I];
            double y = 0;
            for (int c = 0; c < I; ++c) y += double(wr[c]) * bits_to_f(act[(std::size_t(m) * TOPK + k) * I + c]);
            s += double(wts[m * TOPK + k]) * bf16r(float(y));
          }
          const double ref = bf16r(float(s)) / std::sqrt(5.0);
          out_err = std::max(out_err, std::fabs(out[std::size_t(m) * H + r] - ref)), out_ref = std::max(out_ref, std::fabs(ref));
        }
      const double ra = act_err / std::max(act_ref, 1e-30), ro = out_err / std::max(out_ref, 1e-30);
      const double tol = use_q8 ? 0.05 : 0.02;
      const bool ok = ra < tol && ro < tol && (use_q8 || act_off < int(act.size() / 1000 + 1));
      if (!ok) ++bad;
      std::printf("layer %2d %-8s/%-7s M=%d  act max err %.2e (rel %.1e, %d off)  out max err %.2e (rel %.1e)  %s\n", l,
                  ggml::name(up->type), ggml::name(down->type), M, act_err, ra, act_off, out_err, ro, ok ? "ok" : "BAD");
    }
  }
  std::printf(bad ? "FAILED (%d)\n" : "all within tolerance\n", bad);
  return bad ? 1 : 0;
}

// Kernel throughput: moe_up + moe_down with M tokens routed to 8 distinct experts of a 64-expert pool (L2-cold:
// the pool is far larger than L2), per format pair of the file plus NVFP4 (random codes) for comparison.
int bench_gpu(const GgufFile& g) {
  constexpr int H = 2304, I = 1152, NE = 64, TOPK = 8;
  std::mt19937 rng(7);
  std::vector<std::pair<moe::XType, moe::XType>> pairs;
  for (int l = 0;; ++l) {
    const GgufTensor* up = g.find("blk." + std::to_string(l) + ".ffn_gate_up_exps.weight");
    const GgufTensor* down = g.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
    if (!up || !down) break;
    moe::XType a, b;
    if (!xtype_of(up->type, a) || !xtype_of(down->type, b)) return 1;
    if (std::find(pairs.begin(), pairs.end(), std::make_pair(a, b)) == pairs.end()) pairs.push_back({a, b});
  }
  pairs.push_back({moe::XType::NVFP4, moe::XType::NVFP4});
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  for (const auto& [t13, t2] : pairs) {
    const std::size_t mb13 = moe::matrix_bytes(t13, 2 * I, H), mb2 = moe::matrix_bytes(t2, H, I);
    const std::size_t sb13 = moe::scale_bytes(t13, 2 * I, H), sb2 = moe::scale_bytes(t2, H, I);
    std::vector<std::uint8_t> rnd(std::max(mb13, mb2) * NE);
    for (auto& v : rnd) v = std::uint8_t(rng() & 0x77);  // finite codes / scales for every format
    ingine::DeviceBuffer d13(mb13 * NE), d2(mb2 * NE), ds13(std::max<std::size_t>(sb13 * NE, 16)),
        ds2(std::max<std::size_t>(sb2 * NE, 16)), dfac(NE * 4);
    CUDA_CHECK(cudaMemcpy(d13.p, rnd.data(), mb13 * NE, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d2.p, rnd.data(), mb2 * NE, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds13.p, rnd.data(), ds13.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds2.p, rnd.data(), ds2.bytes, cudaMemcpyHostToDevice));
    std::vector<float> fac(NE, 1e-3f);
    CUDA_CHECK(cudaMemcpy(dfac.p, fac.data(), NE * 4, cudaMemcpyHostToDevice));
    for (int M : {1, 4, 8}) {
      std::vector<std::uint16_t> x(std::size_t(M) * H, 0x3c00);
      std::vector<int> idx(std::size_t(M) * TOPK);
      std::vector<float> wts(idx.size(), 1.f);
      ingine::DeviceBuffer dx(x.size() * 2), didx(idx.size() * 4 * 64), dw(wts.size() * 4),
          dact(std::size_t(M) * TOPK * I * 2), dconv(std::size_t(H) * 16), dstate(std::size_t(3) * H * 4),
          dout(std::size_t(M) * H * 4);
      CUDA_CHECK(cudaMemcpy(dx.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dw.p, wts.data(), wts.size() * 4, cudaMemcpyHostToDevice));
      // 64 routings, cycled, each token's 8 experts distinct (tokens share some)
      std::vector<int> all(idx.size() * 64);
      for (int it = 0; it < 64; ++it)
        for (int m = 0; m < M; ++m) {
          std::vector<int> perm(NE);
          for (int e = 0; e < NE; ++e) perm[e] = e;
          std::shuffle(perm.begin(), perm.end(), rng);
          for (int k = 0; k < TOPK; ++k) all[std::size_t(it) * idx.size() + m * TOPK + k] = perm[k];
        }
      CUDA_CHECK(cudaMemcpy(didx.p, all.data(), all.size() * 4, cudaMemcpyHostToDevice));
      dconv.fill(0), dstate.fill(0);
      std::size_t bytes = 0;  // unique experts' weight bytes per call (average over the 64 routings)
      for (int it = 0; it < 64; ++it) {
        std::vector<int> u(all.begin() + std::ptrdiff_t(it * idx.size()), all.begin() + std::ptrdiff_t((it + 1) * idx.size()));
        std::sort(u.begin(), u.end());
        bytes += std::size_t(std::unique(u.begin(), u.end()) - u.begin()) * (mb13 + mb2 + sb13 + sb2);
      }
      const bool q8 = std::getenv("QUILL_CHECK_Q8") != nullptr && moe::is_ggml(t13);
      ingine::DeviceBuffer xq(std::size_t(M) * H), xs(std::size_t(M) * H / 32 * 4), aq(std::size_t(M) * TOPK * I),
          as(std::size_t(M) * TOPK * I / 32 * 4);
      auto run = [&](int it) {
        const int* id = static_cast<const int*>(didx.p) + std::size_t(it % 64) * idx.size();
        if (q8) {
          moe::quant_rows(static_cast<const __nv_bfloat16*>(dx.p), M, H, static_cast<std::int8_t*>(xq.p), static_cast<float*>(xs.p), nullptr);
          moe::moe_up_q8(static_cast<const std::int8_t*>(xq.p), static_cast<const float*>(xs.p), M, id, d13.p, t13,
                         static_cast<__nv_bfloat16*>(dact.p), nullptr);
          moe::quant_rows(static_cast<const __nv_bfloat16*>(dact.p), M * TOPK, I, static_cast<std::int8_t*>(aq.p),
                          static_cast<float*>(as.p), nullptr);
          moe::moe_down_q8(static_cast<const std::int8_t*>(aq.p), static_cast<const float*>(as.p), M, id,
                           static_cast<const float*>(dw.p), d2.p, t2, static_cast<const float*>(dconv.p),
                           static_cast<float*>(dstate.p), static_cast<float*>(dout.p), nullptr, nullptr);
          return;
        }
        moe::moe_up(static_cast<const __nv_bfloat16*>(dx.p), M, id, d13.p, ds13.p, static_cast<const float*>(dfac.p), t13,
                    static_cast<__nv_bfloat16*>(dact.p), false, nullptr);
        moe::moe_down(static_cast<const __nv_bfloat16*>(dact.p), M, id, static_cast<const float*>(dw.p), d2.p, ds2.p,
                      static_cast<const float*>(dfac.p), t2, static_cast<const float*>(dconv.p),
                      static_cast<float*>(dstate.p), static_cast<float*>(dout.p), nullptr, false, nullptr);
      };
      for (int it = 0; it < 20; ++it) run(it);
      const int N = 640;
      CUDA_CHECK(cudaEventRecord(e0));
      for (int it = 0; it < N; ++it) run(it);
      CUDA_CHECK(cudaEventRecord(e1));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      const double us = ms * 1e3 / N;
      std::printf("%-8s/%-7s M=%d  %7.1f us/call  %6.1f GB/s  %5.1f us per unique expert\n",
                  t13 == moe::XType::NVFP4 ? "NVFP4" : ggml_name_of(t13), t2 == moe::XType::NVFP4 ? "NVFP4" : ggml_name_of(t2), M,
                  us, double(bytes) / 64 / (us * 1e3), us / (double(bytes) / 64 / double(mb13 + mb2 + sb13 + sb2)));
    }
  }
  return 0;
}

// The CPU tier's int8 row dots (one input) against FP64 dots of the host-decoded rows, every expert type of the
// file, plus the tier's decode + dot rate on a whole expert matrix.
int check_cpu(const GgufFile& g) {
  constexpr int H = 2304, I = 1152;
  std::mt19937 rng(99);
  std::normal_distribution<float> nd(0.f, 1.f);
  int bad = 0;
  std::vector<std::pair<moe::XType, bool>> done;
  for (int l = 0;; ++l) {
    const GgufTensor* up = g.find("blk." + std::to_string(l) + ".ffn_gate_up_exps.weight");
    const GgufTensor* down = g.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
    if (!up || !down) break;
    for (const GgufTensor* t : {up, down}) {
      moe::XType x;
      if (!xtype_of(t->type, x)) return 1;
      const bool w13 = t == up;
      if (std::find(done.begin(), done.end(), std::make_pair(x, w13)) != done.end()) continue;
      done.push_back({x, w13});
      const int rows = w13 ? 2 * I : H, cols = w13 ? H : I;
      const std::size_t mb = moe::matrix_bytes(x, rows, cols);
      std::vector<std::uint8_t> raw(mb), planar(mb);
      g.read_range(t->offset + 3 * mb, mb, raw.data());
      moe::repack_planar(x, raw.data(), rows, cols, planar.data(), [&](int r) { return w13 ? (r % 2 ? I + r / 2 : r / 2) : r; });
      std::vector<float> xv(static_cast<std::size_t>(cols)), wv(32);
      for (auto& v : xv) v = nd(rng);
      double max_rel = 0, sum_rel = 0;
      int n = 0;
      for (int r = 0; r < rows; r += 13) {
        double ref = 0, mag = 0;
        for (int c = 0; c < cols / 32; ++c) {
          moe::xq_host::decode_chunk(x, planar.data(), rows, cols, r, c, wv.data());
          for (int k = 0; k < 32; ++k) ref += double(wv[std::size_t(k)]) * xv[std::size_t(32 * c + k)],
                                       mag += std::fabs(double(wv[std::size_t(k)]) * xv[std::size_t(32 * c + k)]);
        }
        const double got = ingine::model::cpu_tier_xq_row_dot(int(x), planar.data(), rows, cols, r, xv.data());
        const double rel = std::fabs(got - ref) / std::max(mag, 1e-20);  // relative to the sum of |products|
        max_rel = std::max(max_rel, rel), sum_rel += rel, ++n;
      }
      // rate: every row of the matrix, one input
      const auto t0 = std::chrono::steady_clock::now();
      float sink = 0;
      std::vector<float> outv(static_cast<std::size_t>(rows));
      for (int rep = 0; rep < 3; ++rep) {
        ingine::model::cpu_tier_xq_matrix_dot(int(x), planar.data(), rows, cols, xv.data(), outv.data());
        sink += outv[0];
      }
      const double s_per = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 3;
      const bool ok = max_rel < 0.02;
      if (!ok) ++bad;
      std::printf("%-8s %-3s max rel err %.2e (mean %.2e)  one core: %6.0f us per matrix, %5.2f GB/s%s  %s\n",
                  ggml_name_of(x), w13 ? "w13" : "w2", max_rel, sum_rel / n, s_per * 1e6, double(mb) / s_per / 1e9,
                  sink == 12345.f ? "!" : "", ok ? "ok" : "BAD");
    }
  }
  std::printf(bad ? "FAILED (%d)\n" : "all within tolerance\n", bad);
  return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: quill-gguf info|check-host|check-gpu <file.gguf>\n");
    return 2;
  }
  try {
    const GgufFile g(argv[2]);
    const std::string cmd = argv[1];
    if (cmd == "info") return info(g);
    if (cmd == "check-host") return check_host(g);
    if (cmd == "check-gpu") return check_gpu(g);
    if (cmd == "bench-gpu") return bench_gpu(g);
    if (cmd == "check-cpu") return check_cpu(g);
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
