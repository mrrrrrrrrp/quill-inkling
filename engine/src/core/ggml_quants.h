// quill: ggml tensor types of GGUF files (the subset the Inkling-2-Mini GSQ-RCO GGUFs use): sizes and reference
// dequantisation on the host. The dequantisers follow llama.cpp ggml/src/ggml-quants.c (MIT) value for value; they
// are the oracle for the expert kernels and convert the dense GGUF tensors at load.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace ingine::ggml {

// ggml_type values as stored in GGUF tensor infos
enum class Type : std::uint32_t {
  F32 = 0,
  F16 = 1,
  Q8_0 = 8,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  IQ2_XXS = 16,
  IQ2_XS = 17,
  IQ3_XXS = 18,
  IQ1_S = 19,
  IQ4_NL = 20,
  IQ3_S = 21,
  IQ2_S = 22,
  IQ4_XS = 23,
  BF16 = 30,
  Q2_0 = 42,
};

bool known(std::uint32_t t);
const char* name(Type t);
int block_elems(Type t);   // elements per block (1 for F32 / F16 / BF16)
int block_bytes(Type t);   // bytes per block
// bytes of `n` elements (n a multiple of block_elems)
inline std::size_t row_bytes(Type t, std::int64_t n) {
  return std::size_t(n / block_elems(t)) * std::size_t(block_bytes(t));
}

float f16_to_f32(std::uint16_t h);

// y[0..n) = the values of `n` consecutive elements stored at x (n a multiple of block_elems)
void dequant_row(Type t, const void* x, float* y, std::int64_t n);

}  // namespace ingine::ggml
