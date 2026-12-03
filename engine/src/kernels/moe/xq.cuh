// quill: device loads and decoding of planar ggml expert chunks (xq.h). A chunk is 32 consecutive columns of one
// row; decode() yields its values as 16 bf16x2 words, word p = elements (2p, 2p+1), each bf16(fp32(d * scale * q)):
// one rounding of the exact ggml value (ggml's dequantisation computes the same products in fp32).
#pragma once

#include "core/ggml_tables.h"
#include "kernels/common/l2.cuh"
#include "kernels/moe/xq.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ingine::kernels::moe::xq {

static __device__ const std::uint64_t d_iq2xxs_grid[256] = {QUILL_GGML_IQ2XXS_GRID};
static __device__ const std::uint64_t d_iq2xs_grid[512] = {QUILL_GGML_IQ2XS_GRID};
static __device__ const std::uint64_t d_iq2s_grid[1024] = {QUILL_GGML_IQ2S_GRID};
static __device__ const std::uint32_t d_iq3xxs_grid[256] = {QUILL_GGML_IQ3XXS_GRID};
static __device__ const std::uint32_t d_iq3s_grid[512] = {QUILL_GGML_IQ3S_GRID};
static __device__ const std::uint64_t d_iq1s_grid[2048] = {QUILL_GGML_IQ1S_GRID};
static __device__ const std::int8_t d_kvalues_iq4nl[16] = {QUILL_GGML_KVALUES_IQ4NL};

// ksigns_iq2xs[i]: the 7 stored sign bits plus an 8th that makes the count of set bits even
__device__ __forceinline__ std::uint32_t ksign(std::uint32_t i) { return i | ((__popc(i) & 1u) << 7); }

// The grid of a codebook type (bytes; 0: none). Kernels may copy it to shared memory (load_grid) and pass that copy
// to xdecode: a warp's 32 random lookups then cost a few bank conflicts instead of one L1 wavefront per cache line.
template <XType T>
constexpr int grid_bytes() {
  if constexpr (T == XType::IQ1_S) return 2048 * 8;
  else if constexpr (T == XType::IQ2_XXS) return 256 * 8;
  else if constexpr (T == XType::IQ2_XS) return 512 * 8;
  else if constexpr (T == XType::IQ2_S) return 1024 * 8;
  else if constexpr (T == XType::IQ3_XXS) return 256 * 4;
  else if constexpr (T == XType::IQ3_S) return 512 * 4;
  else return 0;
}
template <XType T>
__device__ __forceinline__ const void* grid_global() {
  if constexpr (T == XType::IQ1_S) return d_iq1s_grid;
  else if constexpr (T == XType::IQ2_XXS) return d_iq2xxs_grid;
  else if constexpr (T == XType::IQ2_XS) return d_iq2xs_grid;
  else if constexpr (T == XType::IQ2_S) return d_iq2s_grid;
  else if constexpr (T == XType::IQ3_XXS) return d_iq3xxs_grid;
  else if constexpr (T == XType::IQ3_S) return d_iq3s_grid;
  else return nullptr;
}
// cooperative copy of the grid into `smem` (16-byte aligned); the caller synchronises
template <XType T>
__device__ __forceinline__ void load_grid(void* smem, int tid, int nthreads) {
  constexpr int N = grid_bytes<T>() / 16;
  if constexpr (N > 0) {
    const uint4* src = static_cast<const uint4*>(grid_global<T>());
    uint4* dst = static_cast<uint4*>(smem);
    for (int i = tid; i < N; i += nthreads) dst[i] = __ldg(src + i);
  }
}

// IQ4_NL values of 8 nibbles (the 4 low nibbles of w's bytes -> x, the 4 high nibbles -> y), as int8 bytes; ggml's
// get_int_from_table_16 (llama.cpp ggml-cuda/vecdotq.cuh, MIT): __byte_perm selects with 3-bit indices, the 4th
// index bit picks between the table's low and high halves
__device__ __forceinline__ void iq4nl_lookup(std::uint32_t w, std::uint32_t& x, std::uint32_t& y) {
  constexpr std::uint32_t T0 = 0xbfad9881u, T1 = 0xf6eaddcfu, T2 = 0x26190d01u, T3 = 0x71594535u;  // kvalues_iq4nl
  std::uint32_t tmp[2];
  const std::uint32_t sel = 0x32103210u | ((w & 0x88888888u) >> 1);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const std::uint32_t lo = __byte_perm(T0, T1, w >> (16 * i));
    const std::uint32_t hi = __byte_perm(T2, T3, w >> (16 * i));
    tmp[i] = __byte_perm(lo, hi, sel >> (16 * i));
  }
  x = __byte_perm(tmp[0], tmp[1], 0x6420);
  y = __byte_perm(tmp[0], tmp[1], 0x7531);
}
// two int8 bytes (sel picks them, as __byte_perm with 0x64 bytes) -> exact float2 via the half magic 1024 + 128 + v
__device__ __forceinline__ float2 i8pair(std::uint32_t biased, std::uint32_t sel) {
  const std::uint32_t h = __byte_perm(biased, 0x64646464u, sel);
  const __half2 v = __hsub2(*reinterpret_cast<const __half2*>(&h), __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480)));
  return __half22float2(v);
}

// ------------------------------------------------------------------------------------------------- loads
// Weights stream once per step: non-coherent, no L1 allocation, L2 evict-first (kernels/common/l2.cuh) when hinted;
// `pol` is l2::policy<l2::Evict::first>().
constexpr bool kHint = l2::hinted<l2::Evict::first>;
__device__ __forceinline__ std::uint32_t ld_u8(const std::uint8_t* p, std::uint64_t pol) {
  std::uint16_t v;
  if constexpr (kHint) asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u8 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
  else asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=h"(v) : "l"(p));
  return v & 0xffu;
}
__device__ __forceinline__ std::uint32_t ld_u16(const std::uint8_t* p, std::uint64_t pol) {
  std::uint16_t v;
  if constexpr (kHint) asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
  else asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ std::uint32_t ld_u32(const std::uint8_t* p, std::uint64_t pol) {
  std::uint32_t v;
  if constexpr (kHint) asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
  else asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ld_u64(const std::uint8_t* p, std::uint64_t pol) {
  uint2 v;
  if constexpr (kHint)
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;" : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
  else asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ld_u128(const std::uint8_t* p, std::uint64_t pol) {
  uint4 v;
  if constexpr (kHint)
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  else
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
template <class T>
__device__ __forceinline__ T ldg_table(const T* p) {
  return __ldg(p);
}

// ------------------------------------------------------------------------------------------------- chunk
// Raw fields of one chunk (32 columns of one row). Unused fields stay zero.
struct XChunk {
  std::uint32_t d = 0;   // f16 bits of the block scale
  uint2 q = {0, 0};      // qs (8 bytes; IQ1_S / IQ2_S: 4 bytes in .x)
  std::uint32_t a = 0;   // IQ3_XXS scales+signs, IQ2_S / IQ3_S signs, IQ1_S qh
  std::uint32_t h = 0;   // IQ2_S / IQ3_S qh
  std::uint32_t s = 0;   // scale byte (IQ2_XS / IQ2_S) or nibble pair (IQ3_S)
  uint4 n = {0, 0, 0, 0};  // IQ4_NL nibbles
};

// chunk c of row `row` of a planar [R, K] matrix at `mat`
template <XType T, int R, int K>
__device__ __forceinline__ XChunk xload(const std::uint8_t* mat, std::size_t row, int c, std::uint64_t pol) {
  constexpr XPlanes P = planes(T);
  constexpr int NB = K / P.qb;
  constexpr int SUB = P.qb / 32;  // chunks per block
  const int b = c / SUB, j = c % SUB;
  const std::size_t blk = row * NB + b;
  XChunk ch;
  ch.d = ld_u16(mat + 2 * blk, pol);
  const std::uint8_t* p0 = mat + plane_offset(T, R, K, 0) + blk * P.pb[0];
  if constexpr (T == XType::IQ1_S) {
    ch.q.x = ld_u32(p0 + 4 * j, pol);
    ch.a = ld_u16(mat + plane_offset(T, R, K, 1) + blk * P.pb[1] + 2 * j, pol);
  } else if constexpr (T == XType::IQ2_XXS) {
    ch.q = ld_u64(p0 + 8 * j, pol);
  } else if constexpr (T == XType::IQ2_XS) {
    ch.q = ld_u64(p0 + 8 * j, pol);
    ch.s = ld_u8(mat + plane_offset(T, R, K, 1) + blk * P.pb[1] + j, pol);
  } else if constexpr (T == XType::IQ2_S) {
    ch.q.x = ld_u32(p0 + 4 * j, pol);
    ch.a = ld_u32(mat + plane_offset(T, R, K, 1) + blk * P.pb[1] + 4 * j, pol);
    ch.h = ld_u8(mat + plane_offset(T, R, K, 2) + blk * P.pb[2] + j, pol);
    ch.s = ld_u8(mat + plane_offset(T, R, K, 3) + blk * P.pb[3] + j, pol);
  } else if constexpr (T == XType::IQ3_XXS) {
    ch.q = ld_u64(p0 + 8 * j, pol);
    ch.a = ld_u32(mat + plane_offset(T, R, K, 1) + blk * P.pb[1] + 4 * j, pol);
  } else if constexpr (T == XType::IQ3_S) {
    ch.q = ld_u64(p0 + 8 * j, pol);
    ch.a = ld_u32(mat + plane_offset(T, R, K, 1) + blk * P.pb[1] + 4 * j, pol);
    ch.h = ld_u8(mat + plane_offset(T, R, K, 2) + blk * P.pb[2] + j, pol);
    ch.s = (ld_u8(mat + plane_offset(T, R, K, 3) + blk * P.pb[3] + j / 2, pol) >> (4 * (j & 1))) & 15u;
  } else if constexpr (T == XType::IQ4_NL) {
    ch.n = ld_u128(p0, pol);
  } else if constexpr (T == XType::Q2_0) {
    ch.q = ld_u64(p0 + 8 * j, pol);
  }
  return ch;
}

__device__ __forceinline__ std::uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<std::uint32_t*>(&v);
}
__device__ __forceinline__ float sgn(float v, std::uint32_t bit) {  // -v when bit != 0
  return __uint_as_float(__float_as_uint(v) ^ (bit << 31));
}

// two bytes of w (selector 0x5140: bytes 0, 1; 0x7362: bytes 2, 3) as an exact half2 1024 + b; minus 1024 below.
// No integer-to-float conversion (a quarter-rate unit): the byte becomes the low mantissa bits of 1024.
__device__ __forceinline__ __half2 bytes_h2(std::uint32_t w, std::uint32_t sel) {
  const std::uint32_t h = __byte_perm(w, 0x64646464u, sel);
  return *reinterpret_cast<const __half2*>(&h);
}

// 8 unsigned grid bytes (two u32), 8 sign bits, scale db -> words o[4 * l .. 4 * l + 3]. Exact: the grid value as a
// half (<= 62), its sign by xor, then the product with db in fp32, rounded once to bf16.
__device__ __forceinline__ void grid8(std::uint32_t lo, std::uint32_t hi, std::uint32_t signs, float db, std::uint32_t* o) {
  const __half2 k1024 = __halves2half2(__ushort_as_half(0x6400), __ushort_as_half(0x6400));
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const __half2 g = __hsub2(bytes_h2(p < 2 ? lo : hi, (p & 1) ? 0x7362 : 0x5140), k1024);
    // sign bits 2p, 2p + 1 -> bits 15, 31
    const std::uint32_t m = ((signs << (15 - 2 * p)) & 0x8000u) | ((signs << (30 - 2 * p)) & 0x80000000u);
    const std::uint32_t gs = *reinterpret_cast<const std::uint32_t*>(&g) ^ m;
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&gs));
    o[p] = pack_bf16(db * f.x, db * f.y);
  }
}

// grid: the type's grid (global d_* table or a shared copy, grid_global / load_grid); unused for IQ4_NL / Q2_0
template <XType T>
__device__ __forceinline__ void xdecode(const XChunk& ch, std::uint32_t (&o)[16], const void* grid = grid_global<T>()) {
  const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(ch.d)));
  if constexpr (T == XType::IQ1_S) {
    const std::uint32_t qh = ch.a;
    const float dl = d * float(2 * ((qh >> 12) & 7) + 1);
    const float delta = qh & 0x8000 ? -0.125f : 0.125f;
    const float dd = dl * delta;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const std::uint64_t g = (static_cast<const std::uint64_t*>(grid)[((ch.q.x >> (8 * l)) & 0xffu) | (((qh >> (3 * l)) & 7u) << 8)]);
      const std::uint32_t w[2] = {std::uint32_t(g) ^ 0x80808080u, std::uint32_t(g >> 32) ^ 0x80808080u};  // v + 128
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = i8pair(w[p >> 1], (p & 1) ? 0x7362 : 0x5140);  // exact int8 values
        o[4 * l + p] = pack_bf16(fmaf(dl, f.x, dd), fmaf(dl, f.y, dd));
      }
    }
  } else if constexpr (T == XType::IQ2_XXS) {
    const float db = d * (0.5f + float(ch.q.y >> 28)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const std::uint64_t g = static_cast<const std::uint64_t*>(grid)[(ch.q.x >> (8 * l)) & 0xffu];
      grid8(std::uint32_t(g), std::uint32_t(g >> 32), ksign((ch.q.y >> (7 * l)) & 127u), db, o + 4 * l);
    }
  } else if constexpr (T == XType::IQ2_XS) {
    const float db0 = d * (0.5f + float(ch.s & 15)) * 0.25f, db1 = d * (0.5f + float(ch.s >> 4)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const std::uint32_t v = ((l < 2 ? ch.q.x : ch.q.y) >> (16 * (l & 1))) & 0xffffu;
      const std::uint64_t g = static_cast<const std::uint64_t*>(grid)[v & 511u];
      grid8(std::uint32_t(g), std::uint32_t(g >> 32), ksign(v >> 9), l < 2 ? db0 : db1, o + 4 * l);
    }
  } else if constexpr (T == XType::IQ2_S) {
    const float db0 = d * (0.5f + float(ch.s & 15)) * 0.25f, db1 = d * (0.5f + float(ch.s >> 4)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const std::uint32_t idx = ((ch.q.x >> (8 * l)) & 0xffu) | ((ch.h << (8 - 2 * l)) & 0x300u);
      const std::uint64_t g = static_cast<const std::uint64_t*>(grid)[idx];
      grid8(std::uint32_t(g), std::uint32_t(g >> 32), (ch.a >> (8 * l)) & 0xffu, l < 2 ? db0 : db1, o + 4 * l);
    }
  } else if constexpr (T == XType::IQ3_XXS) {
    const float db = d * (0.5f + float(ch.a >> 28)) * 0.5f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const std::uint32_t w = l < 2 ? ch.q.x : ch.q.y;
      const std::uint32_t* gt = static_cast<const std::uint32_t*>(grid);
      const std::uint32_t g1 = gt[(w >> (16 * (l & 1))) & 0xffu];
      const std::uint32_t g2 = gt[(w >> (16 * (l & 1) + 8)) & 0xffu];
      grid8(g1, g2, ksign((ch.a >> (7 * l)) & 127u), db, o + 4 * l);
    }
  } else if constexpr (T == XType::IQ3_S) {
    const float db = d * float(1 + 2 * int(ch.s));
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const std::uint32_t w = l < 2 ? ch.q.x : ch.q.y;
      const std::uint32_t i1 = ((w >> (16 * (l & 1))) & 0xffu) | ((ch.h << (8 - 2 * l)) & 256u);
      const std::uint32_t i2 = ((w >> (16 * (l & 1) + 8)) & 0xffu) | ((ch.h << (7 - 2 * l)) & 256u);
      const std::uint32_t* gt = static_cast<const std::uint32_t*>(grid);
      grid8(gt[i1], gt[i2], (ch.a >> (8 * l)) & 0xffu, db, o + 4 * l);
    }
  } else if constexpr (T == XType::IQ4_NL) {
    // word i of the 16 bytes: its low nibbles are elements 4i..4i+3, its high nibbles 16+4i..16+4i+3
    const std::uint32_t w[4] = {ch.n.x, ch.n.y, ch.n.z, ch.n.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      std::uint32_t x, y;
      iq4nl_lookup(w[i], x, y);
      x ^= 0x80808080u, y ^= 0x80808080u;  // int8 v -> unsigned v + 128
      const float2 a = i8pair(x, 0x5140), b = i8pair(x, 0x7362), c = i8pair(y, 0x5140), e = i8pair(y, 0x7362);
      o[2 * i] = pack_bf16(d * a.x, d * a.y), o[2 * i + 1] = pack_bf16(d * b.x, d * b.y);
      o[8 + 2 * i] = pack_bf16(d * c.x, d * c.y), o[8 + 2 * i + 1] = pack_bf16(d * e.x, d * e.y);
    }
  } else if constexpr (T == XType::Q2_0) {
#pragma unroll
    for (int p = 0; p < 16; ++p) {
      const std::uint32_t w = p < 8 ? ch.q.x : ch.q.y;
      const int sh = (4 * p) & 31;  // element 2p at bit 4p of the 64-bit word
      const float v0 = d * float(int((w >> sh) & 3u) - 1);
      const float v1 = d * float(int((w >> (sh + 2)) & 3u) - 1);
      o[p] = pack_bf16(v0, v1);
    }
  }
}

}  // namespace ingine::kernels::moe::xq
