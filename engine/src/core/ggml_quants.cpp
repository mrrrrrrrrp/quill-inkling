// quill: ggml types and host dequantisation (ggml_quants.h). Ported from llama.cpp ggml/src/ggml-quants.c (MIT).
#include "core/ggml_quants.h"

#include "core/ggml_tables.h"

#include <cstring>
#include <stdexcept>

namespace ingine::ggml {
namespace {

constexpr int QK_K = 256;
constexpr float IQ1S_DELTA = 0.125f;

constexpr std::uint64_t iq2xxs_grid[256] = {QUILL_GGML_IQ2XXS_GRID};
constexpr std::uint64_t iq2xs_grid[512] = {QUILL_GGML_IQ2XS_GRID};
constexpr std::uint64_t iq2s_grid[1024] = {QUILL_GGML_IQ2S_GRID};
constexpr std::uint32_t iq3xxs_grid[256] = {QUILL_GGML_IQ3XXS_GRID};
constexpr std::uint32_t iq3s_grid[512] = {QUILL_GGML_IQ3S_GRID};
constexpr std::uint64_t iq1s_grid[2048] = {QUILL_GGML_IQ1S_GRID};
constexpr std::uint8_t ksigns_iq2xs[128] = {QUILL_GGML_KSIGNS_IQ2XS};
constexpr std::int8_t kvalues_iq4nl[16] = {QUILL_GGML_KVALUES_IQ4NL};
constexpr std::uint8_t kmask_iq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};

inline std::uint16_t u16(const std::uint8_t* p) {
  std::uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}
inline std::uint32_t u32(const std::uint8_t* p) {
  std::uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
inline const std::uint8_t* grid8(const std::uint64_t* g, int i) { return reinterpret_cast<const std::uint8_t*>(g + i); }
inline const std::uint8_t* grid4(const std::uint32_t* g, int i) { return reinterpret_cast<const std::uint8_t*>(g + i); }

void get_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t* d, std::uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63, *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

// ---- one block each; b points at the block, y receives block_elems values

void q8_0(const std::uint8_t* b, float* y) {
  const float d = f16_to_f32(u16(b));
  for (int j = 0; j < 32; ++j) y[j] = float(std::int8_t(b[2 + j])) * d;
}

void q2_0(const std::uint8_t* b, float* y) {  // 00 = -1, 01 = 0, 10 = +1, 11 = +2
  const float d = f16_to_f32(u16(b));
  for (int j = 0; j < 64; ++j) y[j] = float(int((b[2 + j / 4] >> ((j % 4) * 2)) & 3) - 1) * d;
}

void iq4_nl(const std::uint8_t* b, float* y) {
  const float d = f16_to_f32(u16(b));
  const std::uint8_t* qs = b + 2;
  for (int j = 0; j < 16; ++j) y[j] = d * kvalues_iq4nl[qs[j] & 0xf], y[j + 16] = d * kvalues_iq4nl[qs[j] >> 4];
}

void q4_k(const std::uint8_t* b, float* y) {  // d, dmin, scales[12], qs[128]
  const float d = f16_to_f32(u16(b)), mn = f16_to_f32(u16(b + 2));
  const std::uint8_t* sc = b + 4;
  const std::uint8_t* q = b + 16;
  int is = 0;
  for (int j = 0; j < QK_K; j += 64) {
    std::uint8_t s, m;
    get_scale_min_k4(is + 0, sc, &s, &m);
    const float d1 = d * s, m1 = mn * m;
    get_scale_min_k4(is + 1, sc, &s, &m);
    const float d2 = d * s, m2 = mn * m;
    for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
    for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
    q += 32, is += 2;
  }
}

void q5_k(const std::uint8_t* b, float* y) {  // d, dmin, scales[12], qh[32], qs[128]
  const float d = f16_to_f32(u16(b)), mn = f16_to_f32(u16(b + 2));
  const std::uint8_t* sc = b + 4;
  const std::uint8_t* qh = b + 16;
  const std::uint8_t* ql = b + 48;
  int is = 0;
  std::uint8_t u1 = 1, u2 = 2;
  for (int j = 0; j < QK_K; j += 64) {
    std::uint8_t s, m;
    get_scale_min_k4(is + 0, sc, &s, &m);
    const float d1 = d * s, m1 = mn * m;
    get_scale_min_k4(is + 1, sc, &s, &m);
    const float d2 = d * s, m2 = mn * m;
    for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
    for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
    ql += 32, is += 2;
    u1 <<= 2, u2 <<= 2;
  }
}

void q6_k(const std::uint8_t* b, float* y) {  // ql[128], qh[64], scales[16] (int8), d
  const std::uint8_t* ql = b;
  const std::uint8_t* qh = b + 128;
  const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(b + 192);
  const float d = f16_to_f32(u16(b + 208));
  for (int n = 0; n < QK_K; n += 128) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = int((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
      const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
      const int q3 = int((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
      const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
      y[l + 0] = d * sc[is + 0] * q1;
      y[l + 32] = d * sc[is + 2] * q2;
      y[l + 64] = d * sc[is + 4] * q3;
      y[l + 96] = d * sc[is + 6] * q4;
    }
    y += 128, ql += 64, qh += 32, sc += 8;
  }
}

void iq4_xs(const std::uint8_t* b, float* y) {  // d, scales_h u16, scales_l[4], qs[128]
  const float d = f16_to_f32(u16(b));
  const std::uint16_t sh = u16(b + 2);
  const std::uint8_t* sl = b + 4;
  const std::uint8_t* qs = b + 8;
  for (int ib = 0; ib < QK_K / 32; ++ib) {
    const int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((sh >> 2 * ib) & 3) << 4);
    const float dl = d * float(ls - 32);
    for (int j = 0; j < 16; ++j) y[j] = dl * kvalues_iq4nl[qs[j] & 0xf], y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
    y += 32, qs += 16;
  }
}

void iq2_xxs(const std::uint8_t* b, float* y) {  // d, qs u16[32]
  const float d = f16_to_f32(u16(b));
  for (int ib = 0; ib < QK_K / 32; ++ib) {
    const std::uint8_t* q = b + 2 + 8 * ib;
    const std::uint32_t a1 = u32(q + 4);
    const float db = d * (0.5f + float(a1 >> 28)) * 0.25f;
    for (int l = 0; l < 4; ++l) {
      const std::uint8_t* g = grid8(iq2xxs_grid, q[l]);
      const std::uint8_t signs = ksigns_iq2xs[(a1 >> 7 * l) & 127];
      for (int j = 0; j < 8; ++j) y[j] = db * g[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
      y += 8;
    }
  }
}

void iq2_xs(const std::uint8_t* b, float* y) {  // d, qs u16[32], scales[8]
  const float d = f16_to_f32(u16(b));
  const std::uint8_t* scales = b + 66;
  for (int ib = 0; ib < QK_K / 32; ++ib) {
    const float db[2] = {d * (0.5f + float(scales[ib] & 0xf)) * 0.25f, d * (0.5f + float(scales[ib] >> 4)) * 0.25f};
    for (int l = 0; l < 4; ++l) {
      const std::uint16_t q = u16(b + 2 + 2 * (4 * ib + l));
      const std::uint8_t* g = grid8(iq2xs_grid, q & 511);
      const std::uint8_t signs = ksigns_iq2xs[q >> 9];
      for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * g[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
      y += 8;
    }
  }
}

void iq2_s(const std::uint8_t* b, float* y) {  // d, qs[64] (32 grid + 32 signs), qh[8], scales[8]
  const float d = f16_to_f32(u16(b));
  const std::uint8_t* qs = b + 2;
  const std::uint8_t* signs = qs + 32;
  const std::uint8_t* qh = b + 66;
  const std::uint8_t* scales = b + 74;
  for (int ib = 0; ib < QK_K / 32; ++ib) {
    const float db[2] = {d * (0.5f + float(scales[ib] & 0xf)) * 0.25f, d * (0.5f + float(scales[ib] >> 4)) * 0.25f};
    for (int l = 0; l < 4; ++l) {
      const std::uint8_t* g = grid8(iq2s_grid, qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300));
      for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * g[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
      y += 8;
    }
    qs += 4, signs += 4;
  }
}

void iq3_xxs(const std::uint8_t* b, float* y) {  // d, qs[64] grid, 32 bytes scales+signs
  const float d = f16_to_f32(u16(b));
  const std::uint8_t* qs = b + 2;
  const std::uint8_t* sas = b + 2 + 64;
  for (int ib = 0; ib < QK_K / 32; ++ib) {
    const std::uint32_t a = u32(sas + 4 * ib);
    const float db = d * (0.5f + float(a >> 28)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
      const std::uint8_t signs = ksigns_iq2xs[(a >> 7 * l) & 127];
      const std::uint8_t* g1 = grid4(iq3xxs_grid, qs[2 * l]);
      const std::uint8_t* g2 = grid4(iq3xxs_grid, qs[2 * l + 1]);
      for (int j = 0; j < 4; ++j) {
        y[j] = db * g1[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
        y[j + 4] = db * g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
      }
      y += 8;
    }
    qs += 8;
  }
}

void iq3_s(const std::uint8_t* b, float* y) {  // d, qs[64], qh[8], signs[32], scales[4]
  const float d = f16_to_f32(u16(b));
  const std::uint8_t* qs = b + 2;
  const std::uint8_t* qh = b + 66;
  const std::uint8_t* signs = b + 74;
  const std::uint8_t* scales = b + 106;
  for (int ib = 0; ib < QK_K / 32; ++ib) {
    const float db = d * float(1 + 2 * ((scales[ib / 2] >> (4 * (ib % 2))) & 0xf));
    for (int l = 0; l < 4; ++l) {
      const std::uint8_t* g1 = grid4(iq3s_grid, qs[2 * l] | ((qh[ib] << (8 - 2 * l)) & 256));
      const std::uint8_t* g2 = grid4(iq3s_grid, qs[2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256));
      for (int j = 0; j < 4; ++j) {
        y[j] = db * g1[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
        y[j + 4] = db * g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
      }
      y += 8;
    }
    qs += 8, signs += 4;
  }
}

void iq1_s(const std::uint8_t* b, float* y) {  // d, qs[32], qh u16[8]
  const float d = f16_to_f32(u16(b));
  const std::uint8_t* qs = b + 2;
  for (int ib = 0; ib < QK_K / 32; ++ib) {
    const std::uint16_t qh = u16(b + 34 + 2 * ib);
    const float dl = d * float(2 * ((qh >> 12) & 7) + 1);
    const float delta = qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
    for (int l = 0; l < 4; ++l) {
      const std::int8_t* g = reinterpret_cast<const std::int8_t*>(iq1s_grid + (qs[l] | (((qh >> 3 * l) & 7) << 8)));
      for (int j = 0; j < 8; ++j) y[j] = dl * (float(g[j]) + delta);
      y += 8;
    }
    qs += 4;
  }
}

}  // namespace

float f16_to_f32(std::uint16_t h) {
  const std::uint32_t s = std::uint32_t(h & 0x8000) << 16;
  std::uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff, w;
  if (e == 0) {
    if (m == 0) {
      w = s;
    } else {  // subnormal: normalise
      e = 127 - 15 + 1;
      while (!(m & 0x400)) m <<= 1, --e;
      w = s | (e << 23) | ((m & 0x3ff) << 13);
    }
  } else if (e == 31) {
    w = s | 0x7f800000u | (m << 13);
  } else {
    w = s | ((e + 127 - 15) << 23) | (m << 13);
  }
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

bool known(std::uint32_t t) {
  switch (Type(t)) {
    case Type::F32: case Type::F16: case Type::Q8_0: case Type::Q4_K: case Type::Q5_K: case Type::Q6_K:
    case Type::IQ2_XXS: case Type::IQ2_XS: case Type::IQ3_XXS: case Type::IQ1_S: case Type::IQ4_NL:
    case Type::IQ3_S: case Type::IQ2_S: case Type::IQ4_XS: case Type::BF16: case Type::Q2_0:
      return true;
  }
  return false;
}

const char* name(Type t) {
  switch (t) {
    case Type::F32: return "F32";
    case Type::F16: return "F16";
    case Type::Q8_0: return "Q8_0";
    case Type::Q4_K: return "Q4_K";
    case Type::Q5_K: return "Q5_K";
    case Type::Q6_K: return "Q6_K";
    case Type::IQ2_XXS: return "IQ2_XXS";
    case Type::IQ2_XS: return "IQ2_XS";
    case Type::IQ3_XXS: return "IQ3_XXS";
    case Type::IQ1_S: return "IQ1_S";
    case Type::IQ4_NL: return "IQ4_NL";
    case Type::IQ3_S: return "IQ3_S";
    case Type::IQ2_S: return "IQ2_S";
    case Type::IQ4_XS: return "IQ4_XS";
    case Type::BF16: return "BF16";
    case Type::Q2_0: return "Q2_0";
  }
  return "?";
}

int block_elems(Type t) {
  switch (t) {
    case Type::F32: case Type::F16: case Type::BF16: return 1;
    case Type::Q8_0: case Type::IQ4_NL: return 32;
    case Type::Q2_0: return 64;
    default: return QK_K;
  }
}

int block_bytes(Type t) {
  switch (t) {
    case Type::F32: return 4;
    case Type::F16: case Type::BF16: return 2;
    case Type::Q8_0: return 34;
    case Type::Q4_K: return 144;
    case Type::Q5_K: return 176;
    case Type::Q6_K: return 210;
    case Type::IQ2_XXS: return 66;
    case Type::IQ2_XS: return 74;
    case Type::IQ3_XXS: return 98;
    case Type::IQ1_S: return 50;
    case Type::IQ4_NL: return 18;
    case Type::IQ3_S: return 110;
    case Type::IQ2_S: return 82;
    case Type::IQ4_XS: return 136;
    case Type::Q2_0: return 18;
  }
  return 0;
}

void dequant_row(Type t, const void* x, float* y, std::int64_t n) {
  const auto* p = static_cast<const std::uint8_t*>(x);
  if (t == Type::F32) {
    std::memcpy(y, p, std::size_t(n) * 4);
    return;
  }
  if (t == Type::F16 || t == Type::BF16) {
    for (std::int64_t i = 0; i < n; ++i) {
      const std::uint16_t h = u16(p + 2 * i);
      if (t == Type::F16) {
        y[i] = f16_to_f32(h);
      } else {
        const std::uint32_t w = std::uint32_t(h) << 16;
        std::memcpy(&y[i], &w, 4);
      }
    }
    return;
  }
  void (*blk)(const std::uint8_t*, float*) = nullptr;
  switch (t) {
    case Type::Q8_0: blk = q8_0; break;
    case Type::Q2_0: blk = q2_0; break;
    case Type::IQ4_NL: blk = iq4_nl; break;
    case Type::Q4_K: blk = q4_k; break;
    case Type::Q5_K: blk = q5_k; break;
    case Type::Q6_K: blk = q6_k; break;
    case Type::IQ4_XS: blk = iq4_xs; break;
    case Type::IQ2_XXS: blk = iq2_xxs; break;
    case Type::IQ2_XS: blk = iq2_xs; break;
    case Type::IQ2_S: blk = iq2_s; break;
    case Type::IQ3_XXS: blk = iq3_xxs; break;
    case Type::IQ3_S: blk = iq3_s; break;
    case Type::IQ1_S: blk = iq1_s; break;
    default: throw std::runtime_error(std::string("ggml: no dequantiser for ") + name(t));
  }
  const int be = block_elems(t), bb = block_bytes(t);
  if (n % be) throw std::runtime_error("ggml: row length not a multiple of the block size");
  for (std::int64_t i = 0; i < n / be; ++i) blk(p + std::size_t(i) * bb, y + std::size_t(i) * be);
}

}  // namespace ingine::ggml
