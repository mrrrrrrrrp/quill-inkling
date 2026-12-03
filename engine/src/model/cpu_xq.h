// quill GSQ-RCO: AVX2 decoding of planar ggml expert chunks (kernels/moe/xq.h) for the CPU tier's int8 dot products.
// A 32-column chunk becomes a vector a of 32 non-negative int8 magnitudes, a vector s whose byte signs (and zeros)
// are the weights', and 8 lane scales ws (lanes 0-3: weights 0-15, 4-7: weights 16-31, matching maddubs + madd):
// weight = sign(s) * a * ws. The dot with int8 inputs x is madd(maddubs(a, sign(x, s)), 1) * ws * x_scale.
//   IQ2 / IQ3:  a = grid value (<= 62), s = +-1 from the sign bits (a lookup table of 8 sign bits -> 8 bytes)
//   IQ1_S:      w = 8 * grid (-1, 0, 1) + delta sign, a = |w|, s = w, scale = dl / 8 (delta = 1/8)
//   IQ4_NL:     w = the int8 table value, scale = d
//   Q2_0:       w = code - 1 (-1 .. 2), scale = d
#pragma once

#include "kernels/moe/xq.h"
#include "kernels/moe/xq_host.h"

#include <immintrin.h>

#include <array>
#include <cstdint>
#include <cstring>

#ifndef _MSC_VER
#define __forceinline inline __attribute__((always_inline))
#endif

namespace ingine::model::cpu_xq {

using kernels::moe::XType;
namespace xh = kernels::moe::xq_host;

struct Planes {  // one row: its d values and its part of each plane
  const std::uint8_t* d = nullptr;
  const std::uint8_t* p[4] = {};
};

inline Planes row_planes(XType t, const std::uint8_t* mat, int rows, int cols, int r) {
  const kernels::moe::XPlanes x = kernels::moe::planes(t);
  const int nb = cols / x.qb;
  Planes rp;
  rp.d = mat + std::size_t(r) * nb * 2;
  for (int k = 0; k < x.n; ++k) rp.p[k] = mat + kernels::moe::plane_offset(t, rows, cols, k) + std::size_t(r) * nb * x.pb[k];
  return rp;
}

template <class V>
inline V ld(const std::uint8_t* p) {
  V v;
  std::memcpy(&v, p, sizeof(V));
  return v;
}

struct SignTables {
  std::uint64_t bits8[256] = {};   // 8 sign bits -> 8 bytes of +1 / -1
  std::uint64_t ksign[128] = {};   // ggml's 7-bit sign index (8th bit = parity) -> 8 bytes of +1 / -1
  constexpr SignTables() {
    for (int i = 0; i < 256; ++i) {
      std::uint64_t v = 0;
      for (int k = 0; k < 8; ++k) v |= std::uint64_t((i >> k) & 1 ? 0xffu : 0x01u) << (8 * k);
      bits8[i] = v;
    }
    for (int i = 0; i < 128; ++i) ksign[i] = bits8[xh::ksigns[i]];
  }
};
inline constexpr SignTables kSigns{};

__forceinline float half(const std::uint8_t* p) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(ld<std::uint16_t>(p)))); }
__forceinline __m256 two_scales(float lo, float hi) { return _mm256_set_m128(_mm_set1_ps(hi), _mm_set1_ps(lo)); }
__forceinline __m256i q4(std::uint64_t a, std::uint64_t b, std::uint64_t c, std::uint64_t d) {
  return _mm256_set_epi64x(std::int64_t(d), std::int64_t(c), std::int64_t(b), std::int64_t(a));
}

// chunk c of the row
template <XType T>
__forceinline void chunk(const Planes& rp, int c, __m256i& a, __m256i& s, __m256& ws) {
  constexpr kernels::moe::XPlanes P = kernels::moe::planes(T);
  constexpr int SUB = P.qb / 32;
  const int b = c / SUB, j = c % SUB;
  const float d = half(rp.d + 2 * b);
  const SignTables& sg = kSigns;
  if constexpr (T == XType::IQ1_S) {
    const std::uint8_t* qs = rp.p[0] + b * 32 + 4 * j;
    const std::uint32_t qh = ld<std::uint16_t>(rp.p[1] + b * 16 + 2 * j);
    __m256i w = q4(xh::iq1s_grid[qs[0] | ((qh << 8) & 0x700)], xh::iq1s_grid[qs[1] | ((qh << 5) & 0x700)],
                   xh::iq1s_grid[qs[2] | ((qh << 2) & 0x700)], xh::iq1s_grid[qs[3] | ((qh >> 1) & 0x700)]);
    w = _mm256_add_epi8(w, w), w = _mm256_add_epi8(w, w), w = _mm256_add_epi8(w, w);  // 8 g
    w = _mm256_add_epi8(w, _mm256_set1_epi8(qh & 0x8000 ? -1 : 1));
    a = _mm256_abs_epi8(w), s = w;
    ws = _mm256_set1_ps(d * float(2 * ((qh >> 12) & 7) + 1) * 0.125f);
  } else if constexpr (T == XType::IQ2_XXS) {
    const std::uint8_t* q = rp.p[0] + b * 64 + 8 * j;
    const std::uint32_t a1 = ld<std::uint32_t>(q + 4);
    a = q4(xh::iq2xxs_grid[q[0]], xh::iq2xxs_grid[q[1]], xh::iq2xxs_grid[q[2]], xh::iq2xxs_grid[q[3]]);
    s = q4(sg.ksign[a1 & 127], sg.ksign[(a1 >> 7) & 127], sg.ksign[(a1 >> 14) & 127], sg.ksign[(a1 >> 21) & 127]);
    ws = _mm256_set1_ps(d * (0.5f + float(a1 >> 28)) * 0.25f);
  } else if constexpr (T == XType::IQ2_XS) {
    const std::uint8_t* q = rp.p[0] + b * 64 + 8 * j;
    const std::uint16_t v0 = ld<std::uint16_t>(q), v1 = ld<std::uint16_t>(q + 2), v2 = ld<std::uint16_t>(q + 4),
                        v3 = ld<std::uint16_t>(q + 6);
    const std::uint8_t sc = rp.p[1][b * 8 + j];
    a = q4(xh::iq2xs_grid[v0 & 511], xh::iq2xs_grid[v1 & 511], xh::iq2xs_grid[v2 & 511], xh::iq2xs_grid[v3 & 511]);
    s = q4(sg.ksign[v0 >> 9], sg.ksign[v1 >> 9], sg.ksign[v2 >> 9], sg.ksign[v3 >> 9]);
    ws = two_scales(d * (0.5f + float(sc & 15)) * 0.25f, d * (0.5f + float(sc >> 4)) * 0.25f);
  } else if constexpr (T == XType::IQ2_S) {
    const std::uint8_t* qs = rp.p[0] + b * 32 + 4 * j;
    const std::uint8_t* sb = rp.p[1] + b * 32 + 4 * j;
    const std::uint32_t qh = rp.p[2][b * 8 + j];
    const std::uint8_t sc = rp.p[3][b * 8 + j];
    a = q4(xh::iq2s_grid[qs[0] | ((qh << 8) & 0x300)], xh::iq2s_grid[qs[1] | ((qh << 6) & 0x300)],
           xh::iq2s_grid[qs[2] | ((qh << 4) & 0x300)], xh::iq2s_grid[qs[3] | ((qh << 2) & 0x300)]);
    s = q4(sg.bits8[sb[0]], sg.bits8[sb[1]], sg.bits8[sb[2]], sg.bits8[sb[3]]);
    ws = two_scales(d * (0.5f + float(sc & 15)) * 0.25f, d * (0.5f + float(sc >> 4)) * 0.25f);
  } else if constexpr (T == XType::IQ3_XXS) {
    const std::uint8_t* q = rp.p[0] + b * 64 + 8 * j;
    const std::uint32_t a1 = ld<std::uint32_t>(rp.p[1] + b * 32 + 4 * j);
    a = _mm256_setr_epi32(int(xh::iq3xxs_grid[q[0]]), int(xh::iq3xxs_grid[q[1]]), int(xh::iq3xxs_grid[q[2]]),
                          int(xh::iq3xxs_grid[q[3]]), int(xh::iq3xxs_grid[q[4]]), int(xh::iq3xxs_grid[q[5]]),
                          int(xh::iq3xxs_grid[q[6]]), int(xh::iq3xxs_grid[q[7]]));
    s = q4(sg.ksign[a1 & 127], sg.ksign[(a1 >> 7) & 127], sg.ksign[(a1 >> 14) & 127], sg.ksign[(a1 >> 21) & 127]);
    ws = _mm256_set1_ps(d * (0.5f + float(a1 >> 28)) * 0.5f);
  } else if constexpr (T == XType::IQ3_S) {
    const std::uint8_t* q = rp.p[0] + b * 64 + 8 * j;
    const std::uint8_t* sb = rp.p[1] + b * 32 + 4 * j;
    const std::uint32_t qh = rp.p[2][b * 8 + j];
    const int nib = (rp.p[3][b * 4 + j / 2] >> (4 * (j & 1))) & 15;
    a = _mm256_setr_epi32(int(xh::iq3s_grid[q[0] | ((qh << 8) & 256)]), int(xh::iq3s_grid[q[1] | ((qh << 7) & 256)]),
                          int(xh::iq3s_grid[q[2] | ((qh << 6) & 256)]), int(xh::iq3s_grid[q[3] | ((qh << 5) & 256)]),
                          int(xh::iq3s_grid[q[4] | ((qh << 4) & 256)]), int(xh::iq3s_grid[q[5] | ((qh << 3) & 256)]),
                          int(xh::iq3s_grid[q[6] | ((qh << 2) & 256)]), int(xh::iq3s_grid[q[7] | ((qh << 1) & 256)]));
    s = q4(sg.bits8[sb[0]], sg.bits8[sb[1]], sg.bits8[sb[2]], sg.bits8[sb[3]]);
    ws = _mm256_set1_ps(d * float(1 + 2 * nib));
  } else if constexpr (T == XType::IQ4_NL) {
    const __m128i tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xh::kvalues_iq4nl));
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp.p[0] + b * 16));
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i lo = _mm_and_si128(q, m4), hi = _mm_and_si128(_mm_srli_epi16(q, 4), m4);
    const __m256i w = _mm256_set_m128i(_mm_shuffle_epi8(tbl, hi), _mm_shuffle_epi8(tbl, lo));
    a = _mm256_abs_epi8(w), s = w;
    ws = _mm256_set1_ps(d);
  } else {  // Q2_0: element e at bits 2e of the half-block's 8 bytes
    const __m128i q = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(rp.p[0] + b * 16 + 8 * j));
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i t0 = _mm_and_si128(q, m3), t1 = _mm_and_si128(_mm_srli_epi16(q, 2), m3);
    const __m128i t2 = _mm_and_si128(_mm_srli_epi16(q, 4), m3), t3 = _mm_and_si128(_mm_srli_epi16(q, 6), m3);
    const __m128i x01 = _mm_unpacklo_epi8(t0, t1), x23 = _mm_unpacklo_epi8(t2, t3);  // (4k, 4k+1), (4k+2, 4k+3)
    const __m128i e0 = _mm_unpacklo_epi16(x01, x23), e1 = _mm_unpackhi_epi16(x01, x23);  // elements 0..15, 16..31
    const __m256i w = _mm256_sub_epi8(_mm256_set_m128i(e1, e0), _mm256_set1_epi8(1));
    a = _mm256_abs_epi8(w), s = w;
    ws = _mm256_set1_ps(d);
  }
}

}  // namespace ingine::model::cpu_xq
