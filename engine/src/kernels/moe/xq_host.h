// quill: host decoding of planar ggml expert matrices (xq.h), one 32-column chunk at a time. Reference for the GPU
// and CPU-tier kernels; values equal ggml's dequantize_row_* of the original blocks.
#pragma once

#include "core/ggml_tables.h"
#include "kernels/moe/xq.h"

#include <cstdint>
#include <cstring>

namespace ingine::kernels::moe::xq_host {

inline constexpr std::uint64_t iq2xxs_grid[256] = {QUILL_GGML_IQ2XXS_GRID};
inline constexpr std::uint64_t iq2xs_grid[512] = {QUILL_GGML_IQ2XS_GRID};
inline constexpr std::uint64_t iq2s_grid[1024] = {QUILL_GGML_IQ2S_GRID};
inline constexpr std::uint32_t iq3xxs_grid[256] = {QUILL_GGML_IQ3XXS_GRID};
inline constexpr std::uint32_t iq3s_grid[512] = {QUILL_GGML_IQ3S_GRID};
inline constexpr std::uint64_t iq1s_grid[2048] = {QUILL_GGML_IQ1S_GRID};
inline constexpr std::uint8_t ksigns[128] = {QUILL_GGML_KSIGNS_IQ2XS};
inline constexpr std::int8_t kvalues_iq4nl[16] = {QUILL_GGML_KVALUES_IQ4NL};

inline float h2f(std::uint16_t h) {  // IEEE half -> float (normals, subnormals, zero)
  const std::uint32_t s = std::uint32_t(h & 0x8000) << 16;
  std::uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff, w;
  if (e == 0) {
    if (m == 0) {
      w = s;
    } else {
      e = 113;
      while (!(m & 0x400)) m <<= 1, --e;
      w = s | (e << 23) | ((m & 0x3ff) << 13);
    }
  } else if (e == 31) {
    w = s | 0x7f800000u | (m << 13);
  } else {
    w = s | ((e + 112) << 23) | (m << 13);
  }
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

template <class T>
inline T ld(const std::uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}
inline std::uint8_t byte_of(std::uint64_t v, int i) { return std::uint8_t(v >> (8 * i)); }

// A planar matrix [rows, cols] of type t at m: chunk c (columns 32c..32c+31) of row r into y[32].
inline void decode_chunk(XType t, const std::uint8_t* m, int rows, int cols, int r, int c, float* y) {
  const XPlanes p = planes(t);
  const int nb = cols / p.qb;
  const int b = (32 * c) / p.qb, j = ((32 * c) % p.qb) / 32;
  const std::size_t blk = std::size_t(r) * nb + b;
  const float d = h2f(ld<std::uint16_t>(m + 2 * blk));
  const std::uint8_t* P[4] = {};
  for (int k = 0; k < p.n; ++k) P[k] = m + plane_offset(t, rows, cols, k) + blk * p.pb[k];
  switch (t) {
    case XType::IQ1_S: {
      const std::uint32_t qs = ld<std::uint32_t>(P[0] + 4 * j);
      const std::uint16_t qh = ld<std::uint16_t>(P[1] + 2 * j);
      const float dl = d * float(2 * ((qh >> 12) & 7) + 1);
      const float delta = qh & 0x8000 ? -0.125f : 0.125f;
      for (int l = 0; l < 4; ++l) {
        const std::uint64_t g = iq1s_grid[((qs >> (8 * l)) & 0xff) | (((qh >> (3 * l)) & 7) << 8)];
        for (int k = 0; k < 8; ++k) y[8 * l + k] = dl * (float(std::int8_t(byte_of(g, k))) + delta);
      }
      break;
    }
    case XType::IQ2_XXS: {
      const std::uint64_t q = ld<std::uint64_t>(P[0] + 8 * j);
      const std::uint32_t a0 = std::uint32_t(q), a1 = std::uint32_t(q >> 32);
      const float db = d * (0.5f + float(a1 >> 28)) * 0.25f;
      for (int l = 0; l < 4; ++l) {
        const std::uint64_t g = iq2xxs_grid[(a0 >> (8 * l)) & 0xff];
        const std::uint8_t s = ksigns[(a1 >> (7 * l)) & 127];
        for (int k = 0; k < 8; ++k) y[8 * l + k] = db * float(byte_of(g, k)) * ((s >> k) & 1 ? -1.f : 1.f);
      }
      break;
    }
    case XType::IQ2_XS: {
      const std::uint64_t q = ld<std::uint64_t>(P[0] + 8 * j);
      const std::uint8_t sc = P[1][j];
      const float db[2] = {d * (0.5f + float(sc & 15)) * 0.25f, d * (0.5f + float(sc >> 4)) * 0.25f};
      for (int l = 0; l < 4; ++l) {
        const std::uint16_t v = std::uint16_t(q >> (16 * l));
        const std::uint64_t g = iq2xs_grid[v & 511];
        const std::uint8_t s = ksigns[v >> 9];
        for (int k = 0; k < 8; ++k) y[8 * l + k] = db[l / 2] * float(byte_of(g, k)) * ((s >> k) & 1 ? -1.f : 1.f);
      }
      break;
    }
    case XType::IQ2_S: {
      const std::uint32_t qs = ld<std::uint32_t>(P[0] + 4 * j), sg = ld<std::uint32_t>(P[1] + 4 * j);
      const std::uint8_t qh = P[2][j], sc = P[3][j];
      const float db[2] = {d * (0.5f + float(sc & 15)) * 0.25f, d * (0.5f + float(sc >> 4)) * 0.25f};
      for (int l = 0; l < 4; ++l) {
        const std::uint64_t g = iq2s_grid[((qs >> (8 * l)) & 0xff) | ((qh << (8 - 2 * l)) & 0x300)];
        const std::uint8_t s = std::uint8_t(sg >> (8 * l));
        for (int k = 0; k < 8; ++k) y[8 * l + k] = db[l / 2] * float(byte_of(g, k)) * ((s >> k) & 1 ? -1.f : 1.f);
      }
      break;
    }
    case XType::IQ3_XXS: {
      const std::uint64_t q = ld<std::uint64_t>(P[0] + 8 * j);
      const std::uint32_t a = ld<std::uint32_t>(P[1] + 4 * j);
      const float db = d * (0.5f + float(a >> 28)) * 0.5f;
      for (int l = 0; l < 4; ++l) {
        const std::uint8_t s = ksigns[(a >> (7 * l)) & 127];
        const std::uint32_t g1 = iq3xxs_grid[byte_of(q, 2 * l)], g2 = iq3xxs_grid[byte_of(q, 2 * l + 1)];
        for (int k = 0; k < 4; ++k) {
          y[8 * l + k] = db * float((g1 >> (8 * k)) & 0xff) * ((s >> k) & 1 ? -1.f : 1.f);
          y[8 * l + k + 4] = db * float((g2 >> (8 * k)) & 0xff) * ((s >> (k + 4)) & 1 ? -1.f : 1.f);
        }
      }
      break;
    }
    case XType::IQ3_S: {
      const std::uint64_t q = ld<std::uint64_t>(P[0] + 8 * j);
      const std::uint32_t sg = ld<std::uint32_t>(P[1] + 4 * j);
      const std::uint8_t qh = P[2][j];
      const float db = d * float(1 + 2 * ((P[3][j / 2] >> (4 * (j % 2))) & 15));
      for (int l = 0; l < 4; ++l) {
        const std::uint32_t g1 = iq3s_grid[byte_of(q, 2 * l) | ((qh << (8 - 2 * l)) & 256)];
        const std::uint32_t g2 = iq3s_grid[byte_of(q, 2 * l + 1) | ((qh << (7 - 2 * l)) & 256)];
        const std::uint8_t s = std::uint8_t(sg >> (8 * l));
        for (int k = 0; k < 4; ++k) {
          y[8 * l + k] = db * float((g1 >> (8 * k)) & 0xff) * ((s >> k) & 1 ? -1.f : 1.f);
          y[8 * l + k + 4] = db * float((g2 >> (8 * k)) & 0xff) * ((s >> (k + 4)) & 1 ? -1.f : 1.f);
        }
      }
      break;
    }
    case XType::IQ4_NL: {
      const std::uint8_t* q = P[0];
      for (int k = 0; k < 16; ++k) y[k] = d * kvalues_iq4nl[q[k] & 15], y[k + 16] = d * kvalues_iq4nl[q[k] >> 4];
      break;
    }
    case XType::Q2_0: {
      const std::uint64_t q = ld<std::uint64_t>(P[0] + 8 * j);
      for (int k = 0; k < 32; ++k) y[k] = d * float(int((q >> (2 * k)) & 3) - 1);
      break;
    }
    default:
      for (int k = 0; k < 32; ++k) y[k] = 0.f;
  }
}

}  // namespace ingine::kernels::moe::xq_host
