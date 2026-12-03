// quill: routed-expert weight encodings ("x-types") and the planar layout of the ggml i-quant experts.
//
// NVFP4 / MXFP8 are the checkpoint encodings (codes + separate block scales, see moe.h). The others are ggml block
// types read from a GGUF file (the GSQ-RCO quantisations of Inkling-2-Mini). A ggml block covers QB consecutive
// elements of one row and starts with an f16 scale d; its other fields are 4-, 8- or 16-byte groups per 32 elements.
// Stored as is, blocks of 50..110 bytes leave the fields only 2-byte aligned. quill repacks every expert matrix
// [rows, cols] into planes, same bytes in total:
//
//   plane D:  f16 d of every block,            [rows][nb]           (nb = cols / QB blocks per row)
//   plane k:  field k of every block,          [rows][nb][PB[k]]    (k = 0 .. nplanes-1)
//
// planes back to back, each starting at a multiple of 16 bytes (rows is a multiple of 16 for every expert matrix).
// Inside a plane, the bytes of a block's field for 32-element sub-block j start at j * PB[k] / (QB / 32): a sub-
// block's codes are naturally aligned and one 32-column "chunk" needs a few small aligned loads.
//
// w13 rows are stored interleaved as in the checkpoint (row 2i = gate i, 2i+1 = up i); GGUF stores gate rows then up
// rows, the repack reorders them. An expert record is [w13 matrix][w2 matrix].
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define XQ_HD __host__ __device__
#else
#define XQ_HD
#endif

namespace ingine::kernels::moe {

enum class XType : int {
  NVFP4 = 0,
  MXFP8 = 1,
  IQ1_S = 2,
  IQ2_XXS = 3,
  IQ2_XS = 4,
  IQ2_S = 5,
  IQ3_XXS = 6,
  IQ3_S = 7,
  IQ4_NL = 8,
  Q2_0 = 9,
};
inline constexpr int XTYPES = 10;

XQ_HD constexpr bool is_ggml(XType t) { return int(t) >= int(XType::IQ1_S); }

struct XPlanes {
  int qb = 0;            // elements per block
  int n = 0;             // planes after the d plane
  int pb[4] = {};        // bytes per block in each plane
  int raw[4] = {};       // offset of that field inside the ggml block (d is at 0)
  int block = 0;         // ggml block bytes (2 + sum pb)
};

// field order per type: the planes in the order the kernels use them
XQ_HD constexpr XPlanes planes(XType t) {
  switch (t) {
    case XType::IQ1_S: return {256, 2, {32, 16, 0, 0}, {2, 34, 0, 0}, 50};            // qs, qh (u16 per sub-block)
    case XType::IQ2_XXS: return {256, 1, {64, 0, 0, 0}, {2, 0, 0, 0}, 66};            // qs (grid + signs/scale)
    case XType::IQ2_XS: return {256, 2, {64, 8, 0, 0}, {2, 66, 0, 0}, 74};            // qs u16, scales
    case XType::IQ2_S: return {256, 4, {32, 32, 8, 8}, {2, 34, 66, 74}, 82};          // qs, signs, qh, scales
    case XType::IQ3_XXS: return {256, 2, {64, 32, 0, 0}, {2, 66, 0, 0}, 98};          // qs, scales+signs
    case XType::IQ3_S: return {256, 4, {64, 32, 8, 4}, {2, 74, 66, 106}, 110};        // qs, signs, qh, scales
    case XType::IQ4_NL: return {32, 1, {16, 0, 0, 0}, {2, 0, 0, 0}, 18};              // nibbles
    case XType::Q2_0: return {64, 1, {16, 0, 0, 0}, {2, 0, 0, 0}, 18};                // 2-bit codes
    default: return {};
  }
}

// bytes of one [rows, cols] matrix (codes only for NVFP4 / MXFP8: their scales are separate arrays)
XQ_HD constexpr std::size_t matrix_bytes(XType t, int rows, int cols) {
  if (t == XType::NVFP4) return std::size_t(rows) * cols / 2;
  if (t == XType::MXFP8) return std::size_t(rows) * cols;
  const XPlanes p = planes(t);
  return std::size_t(rows) * (cols / p.qb) * p.block;
}
XQ_HD constexpr std::size_t scale_bytes(XType t, int rows, int cols) {
  if (t == XType::NVFP4) return std::size_t(rows) * cols / 16;
  if (t == XType::MXFP8) return std::size_t(rows) * cols / 32;
  return 0;
}

// byte offset of plane k (k = -1: the d plane) inside a planar [rows, cols] matrix
XQ_HD constexpr std::size_t plane_offset(XType t, int rows, int cols, int k) {
  const XPlanes p = planes(t);
  const std::size_t blocks = std::size_t(rows) * (cols / p.qb);
  std::size_t off = blocks * 2;
  if (k < 0) return 0;
  for (int i = 0; i < k; ++i) off += blocks * std::size_t(p.pb[i]);
  return off;
}

// Planar repack of one ggml matrix. raw: rows of ggml blocks (cols / QB blocks each); planar row r is raw row
// src_row(r). out: matrix_bytes(t, rows, cols) bytes.
template <class SrcRow>
inline void repack_planar(XType t, const std::uint8_t* raw, int rows, int cols, std::uint8_t* out, SrcRow src_row) {
  const XPlanes p = planes(t);
  const int nb = cols / p.qb;
  const std::size_t rb = std::size_t(nb) * p.block;
  std::uint8_t* d = out;
  std::uint8_t* pl[4] = {};
  for (int k = 0; k < p.n; ++k) pl[k] = out + plane_offset(t, rows, cols, k);
  for (int r = 0; r < rows; ++r) {
    const std::uint8_t* row = raw + std::size_t(src_row(r)) * rb;
    for (int b = 0; b < nb; ++b) {
      const std::uint8_t* blk = row + std::size_t(b) * p.block;
      const std::size_t i = std::size_t(r) * nb + b;
      d[2 * i] = blk[0], d[2 * i + 1] = blk[1];
      for (int k = 0; k < p.n; ++k)
        for (int j = 0; j < p.pb[k]; ++j) pl[k][i * p.pb[k] + j] = blk[p.raw[k] + j];
    }
  }
}

}  // namespace ingine::kernels::moe

#undef XQ_HD
