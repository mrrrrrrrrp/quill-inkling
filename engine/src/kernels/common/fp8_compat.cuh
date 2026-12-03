// fp8_compat.cuh - E4M3 -> f16 decodes that also run on sm_80/sm_86 (RTX 30), where there is no cvt.*.e4m3x2.
//
// An E4M3 byte s.eeee.mmm (bias 7) placed in f16 bits as s << 15 | eeee.mmm << 7 is the same value times 2^-8
// (f16 bias 15): normals get exponent field e (true exponent e - 15 = (e - 7) - 8), subnormals (e = 0) land on f16
// subnormals with the same 2^-8 factor. One exact multiply by 2^8 restores it. NaN (0x7f / 0xff) is not kept, which
// the engine never stores (scales and caches are saturated finite). On sm_89+ the hardware cvt is used.
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace quill_fp8 {

__device__ __forceinline__ uint32_t f16x2_bits_from_e4m3x2(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<unsigned short>(v)));
    return r;
#else
    const uint32_t lo = ((v & 0x7fu) << 7) | ((v & 0x80u) << 8);
    const uint32_t hi = ((v & 0x7f00u) << 15) | ((v & 0x8000u) << 16);
    const uint32_t bits = lo | hi;
    const __half2 k = __halves2half2(__ushort_as_half(0x5c00), __ushort_as_half(0x5c00));  // 2^8
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&bits), k);
    return *reinterpret_cast<const uint32_t*>(&r);
#endif
}

__device__ __forceinline__ __half2_raw cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t x, __nv_fp8_interpretation_t kind) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    if (kind == __NV_E4M3) {
        const uint32_t b = f16x2_bits_from_e4m3x2(static_cast<uint32_t>(x));
        __half2_raw r;
        r.x = static_cast<unsigned short>(b & 0xffffu);
        r.y = static_cast<unsigned short>(b >> 16);
        return r;
    }
#endif
    return __nv_cvt_fp8x2_to_halfraw2(x, kind);
}

__device__ __forceinline__ __half_raw cvt_fp8_to_halfraw(__nv_fp8_storage_t x, __nv_fp8_interpretation_t kind) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    if (kind == __NV_E4M3) {
        __half_raw r;
        r.x = static_cast<unsigned short>(f16x2_bits_from_e4m3x2(static_cast<uint32_t>(x)) & 0xffffu);
        return r;
    }
#endif
    return __nv_cvt_fp8_to_halfraw(x, kind);
}

}  // namespace quill_fp8
