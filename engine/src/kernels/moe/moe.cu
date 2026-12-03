// Routed-expert kernels for Inkling-2-Mini decode: moe_up (W13 GEMV + softcapped SwiGLU) and moe_down
// (W2 GEMV + routing-weighted sum + post-MLP short conv). Contract: native/KERNELS.md, area `moe`.
//
// Design
// ------
// * Weights are streamed once per call in their checkpoint encoding and decoded in registers to exactly
//   the BF16 values `model.decode_experts` produces (NVFP4: bf16(fp32(code * e4m3_scale) * factor), with
//   code * scale exact in f16; MXFP8: bf16(fp8 * 2^(s-127)), exact). Products run on tensor cores
//   (mma.m16n8k16 bf16 -> fp32): A = 16 weight rows x 16 k, B = 16 k x 8 tokens, so M = 1..8 tokens cost
//   the same weight traffic and instruction count as M = 1 (tokens >= M are zero columns).
// * Work unit: a "chunk" is 32 consecutive columns of one row (NVFP4: 16 B codes + 2 B scales; MXFP8:
//   32 B codes + 1 B scale). A warp owns one 128-column group of a 16-row tile: lane (g = lane/4,
//   t = lane%4) loads chunk 4*group + t of rows g and g+8, so a quad reads 64 B (NVFP4) / 128 B (MXFP8)
//   contiguous per row with 16-byte vector loads that bypass L1. The k order inside an mma is permuted
//   (lane t owns columns 32c+4i..32c+4i+3 of mma i) and B, read with 16-byte loads from L1/L2-resident
//   activations, uses the same permutation, so fragments need no shuffles and no shared memory.
// * Latency hiding: one chunk pair per warp per step and many warps per SM. (Giving a warp several chunks
//   does not help: ptxas sinks the extra loads next to their uses, measured 64% vs 89% of DRAM bandwidth.)
// * Expert deduplication for M > 1: the slots (token, k) that select the same expert share one pass over
//   its weights; tokens that do not select it get zero B columns and their outputs are discarded.
// * moe_up: grid (144 tiles of 16 W13 rows = 8 gate/up pairs) x (M*8 slots); a block whose slot is not the
//   first occurrence of its expert exits at once. 18 warps cover the 18 column groups of K = 2304; their
//   accumulators are summed in a fixed order through shared memory, then gate/up are rounded to BF16 and
//   the activation written for every slot that selected the expert.
// * moe_down: grid of 144 tiles of 16 W2 rows (output channels). A block handles all experts of all tokens
//   for its channels, so the weighted expert sum, its BF16 rounding and the post-MLP conv (with the state
//   update) are fused without atomics, workspaces or extra launches. 18 warps = 2 experts x 9 column
//   groups of K = 1152 per round; the next round's weights and activations are loaded into registers
//   before the current round is computed (ptxas cannot sink them past the round's barriers), so a block
//   keeps 18 KB (NVFP4) / 36 KB (MXFP8) of weights in flight. Per round the 9 partial dots of each expert
//   are summed in a fixed order and rounded to BF16; the weighted sum runs in slot order k = 0..7.
//   (Measured alternatives that were slower at M = 1: one warp per expert with 9 chunk pairs per lane
//   (ptxas sinks the loads), 4-block clusters sharing the tile through DSMEM (2x slower), and L2 prefetch
//   of later rounds.) Only 144 blocks exist, so the ~2 us of prologue/epilogue latency is visible; with
//   pdl (below) the prologue and first weight loads overlap the tail of moe_up.
// * Optional programmatic dependent launch (pdl=True): moe_up waits for its predecessor before reading
//   anything, then lets dependents launch; moe_down reads idx, enumerates experts and issues its first
//   round of weight loads before griddepcontrol.wait, and reads act/wts/conv state only after it. This is
//   only valid when the kernel before moe_down cannot still be writing idx (true for moe_up, which
//   triggers after its own wait). Without pdl both are ordinary stream-ordered launches.
// * Deterministic (fixed reduction orders) and capturable: no allocation, no host sync, current stream;
//   M is a launch-shape parameter of the captured graph and all routing is read from device memory.
// Ported from engine/csrc/moe/moe.cu (kernel bodies unchanged; torch launchers -> raw pointers).
#include "kernels/moe/moe.h"

#include "kernels/common/l2.cuh"
#include "kernels/common/fp8_compat.cuh"
#include "kernels/moe/xq.cuh"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ingine::kernels::moe {
namespace {

constexpr int H = 2304;
constexpr int I = 1152;
constexpr int TOPK = 8;
constexpr int MAXM = 8;
constexpr int TILE = 16;                    // weight rows per block
constexpr int UP_WARPS = H / 128;           // 18: one column group of W13 per warp
constexpr int DOWN_GROUPS = I / 128;        // 9 column groups of W2
constexpr int DOWN_PAR = 2;                 // experts per round
constexpr int DOWN_WARPS = DOWN_GROUPS * DOWN_PAR;

// ------------------------------------------------------------------------------------------- loads

// Expert weights are read once per step: their L2 lines are filled evict-first (kernels/common/l2.cuh), so
// they stop evicting the activations, KV rings and the small kernels' evict-last constants.
constexpr l2::Evict WEIGHT_L2 = l2::Evict::first;

__device__ __forceinline__ uint4 ld_stream(const void* p, std::uint64_t pol) {
    uint4 v;
    if constexpr (l2::hinted<WEIGHT_L2>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
    }
    return v;
}
__device__ __forceinline__ uint16_t ld_scale2(const void* p, std::uint64_t pol) {
    uint16_t v;
    if constexpr (l2::hinted<WEIGHT_L2>) asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    else asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint8_t ld_scale1(const void* p, std::uint64_t pol) {
    uint16_t v;
    if constexpr (l2::hinted<WEIGHT_L2>) asm volatile("ld.global.nc.L2::cache_hint.u8 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    else asm volatile("ld.global.nc.u8 %0, [%1];" : "=h"(v) : "l"(p));
    return uint8_t(v);
}

// Inputs written by earlier kernels (x, act, idx, wts, conv_state) use coherent loads in volatile asm with a
// memory clobber: with programmatic dependent launch the producer may still be running when this kernel
// starts, so these loads must neither be non-coherent (.nc requires data read-only for the kernel's
// lifetime) nor be movable above griddepcontrol.wait (an __ldg is an invariant load the compiler may hoist).
__device__ __forceinline__ uint4 ld_dep(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}
__device__ __forceinline__ int ld_dep(const int* p) {
    int v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ float ld_dep(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

// One 32-column chunk of one row in checkpoint encoding.
template <int FMT>
struct Chunk;
template <>
struct Chunk<0> {  // NVFP4: 32 E2M1 codes (even element in the low nibble) + 2 E4M3 block scales
    uint4 q;
    uint16_t s;
};
template <>
struct Chunk<1> {  // MXFP8: 32 E4M3 codes + 1 E8M0 block scale
    uint4 q0, q1;
    uint8_t s;
};

template <int FMT>
struct Layout {
    // bytes per row of codes / scales for a matrix with K columns
    static constexpr int code_bytes(int K) { return FMT == 0 ? K / 2 : K; }
    static constexpr int scale_bytes(int K) { return FMT == 0 ? K / 16 : K / 32; }
};

template <int FMT>
__device__ __forceinline__ Chunk<FMT> load_chunk(const uint8_t* codes, const uint8_t* scales, int c, std::uint64_t pol) {
    Chunk<FMT> ch;
    if constexpr (FMT == 0) {
        ch.q = ld_stream(codes + 16 * c, pol);
        ch.s = ld_scale2(scales + 2 * c, pol);
    } else {
        ch.q0 = ld_stream(codes + 32 * c, pol);
        ch.q1 = ld_stream(codes + 32 * c + 16, pol);
        ch.s = ld_scale1(scales + c, pol);
    }
    return ch;
}

// ------------------------------------------------------------------------------------------ decode

__device__ __forceinline__ uint32_t f16x2_from_e4m3x2(uint16_t v) {
    return quill_fp8::f16x2_bits_from_e4m3x2(v);  // sm_89+: the cvt; RTX 30: exact bit placement (fp8_compat.cuh)
}

// quill (sm_89): no cvt.f16x2.e2m1x2 before Blackwell. Each nibble s.e1.e0.m is placed into f16 bits as
// (e1 e0 m) << 9 | s << 15, which is the E2M1 value times 2^-14 (exponent field 0 = f16 subnormal, the same
// 0.5 * m step as E2M1's subnormal), then one exact multiply by 2^14 restores it. Bit-identical to the cvt.
__device__ __forceinline__ void f16x2_from_e2m1x4(uint32_t w, uint32_t (&h)[4]) {
    const __half2 k = __halves2half2(__ushort_as_half(0x7400), __ushort_as_half(0x7400));  // 2^14
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t x = (w >> (8 * b)) & 0xffu;
        const uint32_t y = x | (x << 12);  // nibble 0 at bits 0-3, nibble 1 at bits 16-19
        const uint32_t bits = ((y & 0x00070007u) << 9) | ((y & 0x00080008u) << 12);
        const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&bits), k);
        h[b] = *reinterpret_cast<const uint32_t*>(&v);
    }
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

// Decodes a chunk into 16 bf16x2 words (element pairs 0..15) holding exactly decode_experts' values.
__device__ __forceinline__ void decode(const Chunk<0>& ch, float factor, uint32_t (&o)[16]) {
    const uint32_t s2 = f16x2_from_e4m3x2(ch.s);
    const __half2 sc = *reinterpret_cast<const __half2*>(&s2);
    const __half2 slo = __low2half2(sc), shi = __high2half2(sc);
    const uint32_t words[4] = {ch.q.x, ch.q.y, ch.q.z, ch.q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t h[4];
        f16x2_from_e2m1x4(words[w], h);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            // code * scale is exact in f16 (<= 5 significant bits, |v| in [2^-10, 2688]); the factor
            // multiply rounds once in fp32, then to bf16, as in decode_experts.
            const __half2 cs = __hmul2(*reinterpret_cast<const __half2*>(&h[b]), w < 2 ? slo : shi);
            const float2 v = __half22float2(cs);
            o[4 * w + b] = pack_bf16(v.x * factor, v.y * factor);
        }
    }
}

__device__ __forceinline__ void decode(const Chunk<1>& ch, float /*factor*/, uint32_t (&o)[16]) {
    // E8M0 -> 2^(s-127); s = 0 is 2^-127 (fp32 subnormal), s = 255 would be NaN (never produced).
    const float sc = ch.s ? __uint_as_float(uint32_t(ch.s) << 23) : __uint_as_float(0x00400000u);
    const uint32_t words[8] = {ch.q0.x, ch.q0.y, ch.q0.z, ch.q0.w, ch.q1.x, ch.q1.y, ch.q1.z, ch.q1.w};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t h2 = f16x2_from_e4m3x2(uint16_t(words[w] >> (16 * hh)));
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&h2));
            o[2 * w + hh] = pack_bf16(v.x * sc, v.y * sc);  // exact: fp8 value times a power of two
        }
    }
}

// ------------------------------------------------------------------------------------------- mma

__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One warp step: chunk c of rows g and g+8 of a 16-row tile, plus the lane's B column (token g) for the
// same 32 columns (zero if the token does not use this expert).
template <int FMT>
using ChunkOf = std::conditional_t<FMT == 0, Chunk<0>, std::conditional_t<FMT == 1, Chunk<1>, xq::XChunk>>;

template <int FMT>
struct Frag {
    ChunkOf<FMT> r0, r1;
    uint32_t x[16];
    float factor;
};

// Weights: chunk c of rows rin and rin + 8 of the expert matrix [R, K] at `mat` (codes; NVFP4 / MXFP8 block scales
// at `smat`; the ggml types keep theirs in the planes).
template <int FMT, int K, int R>
__device__ __forceinline__ void load_w(Frag<FMT>& f, const uint8_t* mat, const uint8_t* smat, size_t rin, int c,
                                       float factor, std::uint64_t pol) {
    if constexpr (FMT >= 2) {
        f.r0 = xq::xload<XType(FMT), R, K>(mat, rin, c, pol);
        f.r1 = xq::xload<XType(FMT), R, K>(mat, rin + 8, c, pol);
    } else {
        constexpr int CB = Layout<FMT>::code_bytes(K), SB = Layout<FMT>::scale_bytes(K);
        const uint8_t* codes = mat + rin * CB;
        const uint8_t* scales = smat + rin * SB;
        f.r0 = load_chunk<FMT>(codes, scales, c, pol);
        f.r1 = load_chunk<FMT>(codes + 8 * CB, scales + 8 * SB, c, pol);
    }
    f.factor = factor;
}

// Activations: `xrow` is the lane's token activation row (K bf16) or nullptr (zero column).
template <int FMT>
__device__ __forceinline__ void load_x(Frag<FMT>& f, const __nv_bfloat16* xrow, int c) {
    if (xrow) {
        const uint8_t* xp = reinterpret_cast<const uint8_t*>(xrow + 32 * c);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q = ld_dep(xp + 16 * v);
            f.x[4 * v] = q.x, f.x[4 * v + 1] = q.y, f.x[4 * v + 2] = q.z, f.x[4 * v + 3] = q.w;
        }
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) f.x[v] = 0;
    }
}

// Programmatic dependent launch (no-ops when the kernel is launched without the PDL attribute).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
#else  // quill: no programmatic dependent launch before sm_90; stream order already serialises kernels
__device__ __forceinline__ void pdl_wait() { asm volatile("" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() {}
#endif

template <int FMT>
__device__ __forceinline__ void mma_frag(const Frag<FMT>& f, float (&d)[4], const void* grid = nullptr) {
    uint32_t a[16], b[16];
    if constexpr (FMT >= 2) {
        if (!grid) grid = xq::grid_global<XType(FMT)>();
        xq::xdecode<XType(FMT)>(f.r0, a, grid);
        xq::xdecode<XType(FMT)>(f.r1, b, grid);
    } else {
        decode(f.r0, f.factor, a);
        decode(f.r1, f.factor, b);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) mma_bf16(d, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], f.x[2 * i], f.x[2 * i + 1]);
}

// Slots 0..63 (token * 8 + k) whose expert equals e, from a warp-wide view of idx (lo = idx[lane],
// hi = idx[lane + 32], -1 beyond M*8).
__device__ __forceinline__ uint64_t slot_mask(int e, int lo, int hi) {
    const uint32_t m0 = __ballot_sync(0xffffffffu, lo == e);
    const uint32_t m1 = __ballot_sync(0xffffffffu, hi == e);
    return uint64_t(m0) | (uint64_t(m1) << 32);
}

__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// --------------------------------------------------------------------------------------- moe_up

// quill GSQ-RCO: W13 tiles per moe_up block. A block that loads one tile, reduces it and exits leaves the memory
// system idle during its compute and reduction phase; with the small ggml experts that fixed cost dominates. Blocks
// of the ggml formats walk several tiles, the next tile's weights loading under the current tile's work (the
// activation fragments are loaded once). QUILL_UP_TPB (1, 2, 3, 4, 6) overrides.
template <int FMT>
__global__ void __launch_bounds__(UP_WARPS * 32)
moe_up_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ idx, const uint8_t* __restrict__ w,
              const uint8_t* __restrict__ ws, const float* __restrict__ wfactor, int M,
              __nv_bfloat16* __restrict__ out, const int* __restrict__ slot_map,
              const unsigned long long* __restrict__ slot_ptr, long long off_s, HostAssist ha) {
    constexpr int K = H, R = 2 * I;
    constexpr size_t MB = matrix_bytes(XType(FMT), R, K), SBM = scale_bytes(XType(FMT), R, K);
    __shared__ float red[UP_WARPS][32][4];
    __shared__ float tile_out[TILE][MAXM + 1];
    constexpr int GRID_BYTES = FMT >= 2 ? xq::grid_bytes<XType(FMT)>() : 0;
    __shared__ __align__(16) unsigned char grid_smem[GRID_BYTES > 0 ? GRID_BYTES : 16];  // quill: codebook copy

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tpb = (2 * I / TILE) / gridDim.x;  // tiles of this block: tile0 .. tile0 + tpb - 1
    const int tile0 = blockIdx.x * tpb, slot = blockIdx.y;
    const int nslots = M * TOPK;
    pdl_wait();     // x and idx come from earlier kernels
    pdl_trigger();  // moe_down may launch once every block got here (it waits for us before reading act)
    const int lo = lane < nslots ? ld_dep(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? ld_dep(idx + lane + 32) : -1;
    const int e = ld_dep(idx + slot);
    const uint64_t mask = slot_mask(e, lo, hi);
    if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;  // an earlier slot owns this expert
    const int es = slot_map ? slot_map[e] : e;  // quill: pool slot of the expert, -1 = CPU tier
    const bool host = es < 0 && ha.flags && ha.flags[e];  // quill: GPU assist from host memory
    if (es < 0 && !host) return;
    if constexpr (GRID_BYTES > 0) {  // block-uniform from here: every thread reaches the barrier
        xq::load_grid<XType(FMT)>(grid_smem, threadIdx.x, blockDim.x);
        __syncthreads();
    }

    const bool on = g < M && ((mask >> (8 * g)) & 0xffu);
    Frag<FMT> f;
    // quill: an expert's matrix in host memory (GPU assist), in a slot record (slot_ptr) or in per-array pools
    const uint8_t* mat;
    const uint8_t* smat;
    if (host) {
        mat = ha.w + size_t(e) * MB, smat = ha.s + size_t(e) * SBM;
    } else if (slot_ptr) {
        const uint8_t* rec = reinterpret_cast<const uint8_t*>(slot_ptr[es]);
        mat = rec, smat = rec + off_s;
    } else {
        mat = w + size_t(es) * MB, smat = ws + size_t(es) * SBM;
    }
    const float fac = FMT != 0 ? 1.f : host ? ha.fac[2 * e] : wfactor[es];
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
    load_w<FMT, K, R>(f, mat, smat, size_t(tile0) * TILE + g, 4 * warp + t, fac, wpol);
    load_x(f, on ? x + static_cast<size_t>(g) * K : nullptr, 4 * warp + t);
#pragma unroll 1
    for (int ti = 0; ti < tpb; ++ti) {
        const int tile = tile0 + ti;
        Frag<FMT> cur = f;
        if (ti + 1 < tpb) load_w<FMT, K, R>(f, mat, smat, size_t(tile + 1) * TILE + g, 4 * warp + t, fac, wpol);  // next tile
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        mma_frag(cur, d, GRID_BYTES > 0 ? static_cast<const void*>(grid_smem) : nullptr);

#pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
        __syncthreads();
        if (threadIdx.x < 32) {
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ww = 0; ww < UP_WARPS; ++ww)
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
            tile_out[g][2 * t] = s[0];
            tile_out[g][2 * t + 1] = s[1];
            tile_out[g + 8][2 * t] = s[2];
            tile_out[g + 8][2 * t + 1] = s[3];
        }
        __syncthreads();
        if (threadIdx.x < TILE / 2 * MAXM) {
            const int p = threadIdx.x & 7, n = threadIdx.x >> 3;  // gate/up pair p, token n
            uint32_t kmask = n < M ? uint32_t(mask >> (8 * n)) & 0xffu : 0u;
            if (kmask) {
                const float gate = bf16_round(tile_out[2 * p][n]);
                const float up = bf16_round(tile_out[2 * p + 1][n]);
                const float a = tanhf(gate / 4.f) * 4.f * (1.f / (1.f + expf(-gate))) * (tanhf(up / 25.f) * 25.f);
                const __nv_bfloat16 ab = __float2bfloat16_rn(a);
                while (kmask) {
                    const int k = __ffs(kmask) - 1;
                    kmask &= kmask - 1;
                    out[(static_cast<size_t>(n) * TOPK + k) * I + tile * (TILE / 2) + p] = ab;
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------- moe_down

template <int FMT>
__global__ void __launch_bounds__(DOWN_WARPS * 32)
moe_down_kernel(const __nv_bfloat16* __restrict__ act, const int* __restrict__ idx, const float* __restrict__ wts,
                const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                int M, const float* __restrict__ conv_w, float* __restrict__ conv_state, float* __restrict__ out,
                float* __restrict__ conv_hist, const int* __restrict__ slot_map, float* __restrict__ yout,
                const unsigned long long* __restrict__ slot_ptr, long long off_w, long long off_s, HostAssist ha) {
    constexpr int K = I, R = H;
    constexpr int HOSTBIT = 1 << 30;  // quill: uexp entries of GPU-assisted experts (expert index | HOSTBIT)
    constexpr size_t MB = matrix_bytes(XType(FMT), R, K), SBM = scale_bytes(XType(FMT), R, K);
    // quill: double-buffered partials (one barrier per round) and bf16 outputs (exact: already bf16-rounded)
    __shared__ float part[2][DOWN_WARPS][32][4];     // per-warp partial dots of the current round
    __shared__ __nv_bfloat16 ybuf[TOPK * MAXM][TILE][MAXM];  // BF16 expert outputs [unique expert][row][token]
    __shared__ int uexp[TOPK * MAXM];                // unique experts in first-slot order
    __shared__ unsigned long long umask[TOPK * MAXM];  // slots selecting each unique expert
    __shared__ uint8_t slot_u[TOPK * MAXM];          // slot -> unique expert index
    __shared__ int nuniq;
    __shared__ float sbuf[MAXM][TILE];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = M * TOPK;

    if (warp == 0) {
        // idx is read before pdl_wait on purpose: it was written by the router, which completed before
        // moe_up passed its own wait and triggered this launch.
        const int lo = lane < nslots ? ld_dep(idx + lane) : -1;
        const int hi = lane + 32 < nslots ? ld_dep(idx + lane + 32) : -1;
        uint64_t remaining = nslots == 64 ? ~0ull : ((1ull << nslots) - 1);
        int u = 0;
        for (; remaining;) {
            const int s = __ffsll(static_cast<long long>(remaining)) - 1;
            const int e = __shfl_sync(0xffffffffu, s < 32 ? lo : hi, s & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            remaining &= ~mask;
            int es = slot_map ? slot_map[e] : e;  // quill: non-resident experts are the CPU tier's
            if (es < 0 && ha.flags && ha.flags[e]) es = HOSTBIT | e;  // ... unless the GPU assists them
            if (es < 0) {
                if ((mask >> lane) & 1) slot_u[lane] = uint8_t(255);
                if ((mask >> (lane + 32)) & 1) slot_u[lane + 32] = uint8_t(255);
                continue;
            }
            if (lane == 0) uexp[u] = es, umask[u] = mask;
            if ((mask >> lane) & 1) slot_u[lane] = uint8_t(u);
            if ((mask >> (lane + 32)) & 1) slot_u[lane + 32] = uint8_t(u);
            ++u;
        }
        if (lane == 0) nuniq = u;
    }
    __syncthreads();

    const int U = nuniq;
    const int p = warp / DOWN_GROUPS, c = 4 * (warp % DOWN_GROUPS) + t;
    auto xrow = [&](int u) -> const __nv_bfloat16* {
        const uint32_t kmask = g < M ? uint32_t(umask[u] >> (8 * g)) & 0xffu : 0u;
        return kmask ? act + (static_cast<size_t>(g) * TOPK + (__ffs(kmask) - 1)) * K : nullptr;
    };
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
    auto load = [&](int u, Frag<FMT>& f) {
        const int ue = uexp[u];
        const bool host = ue & HOSTBIT;
        const int e = ue & (HOSTBIT - 1);
        const size_t rin = size_t(tile) * TILE + g;
        const uint8_t* mat;
        const uint8_t* smat;
        if (host) {
            mat = ha.w + size_t(e) * MB, smat = ha.s + size_t(e) * SBM;
        } else if (slot_ptr) {
            const uint8_t* rec = reinterpret_cast<const uint8_t*>(slot_ptr[e]);
            mat = rec + off_w, smat = rec + off_s;
        } else {
            mat = w + size_t(e) * MB, smat = ws + size_t(e) * SBM;
        }
        load_w<FMT, K, R>(f, mat, smat, rin, c, FMT != 0 ? 1.f : host ? ha.fac[2 * e + 1] : wfactor[e], wpol);
    };

    // The first round's weights do not depend on moe_up: fetch them before waiting for it (PDL).
    // quill: gridDim.y blocks share a tile's experts (rounds split, y, y + gridDim.y, ...); only with per-slot outputs
    const int split = blockIdx.y, nsplit = gridDim.y, step = DOWN_PAR * nsplit;
    // quill GSQ-RCO: the ggml formats keep two rounds of weights in flight (latency-bound at one block per SM)
    constexpr bool DEEP = false;  // two rounds ahead for the ggml formats: measured neutral (108 vs 110 us at M=4, worse at M=1)
    Frag<FMT> nxt, nxt2;
    if (split * DOWN_PAR + p < U) load(split * DOWN_PAR + p, nxt);
    if (DEEP && split * DOWN_PAR + p + step < U) load(split * DOWN_PAR + p + step, nxt2);
    pdl_wait();
    if (split * DOWN_PAR + p < U) load_x(nxt, xrow(split * DOWN_PAR + p), c);
#pragma unroll 1
    for (int base = split * DOWN_PAR; base < U; base += step) {
        const Frag<FMT> cur = nxt;
        const int u = base + p;
        if constexpr (DEEP) {
            nxt = nxt2;
            if (u + step < U) load_x(nxt, xrow(u + step), c);
            if (u + 2 * step < U) load(u + 2 * step, nxt2);  // the round after next
        } else {
            if (u + step < U) load(u + step, nxt), load_x(nxt, xrow(u + step), c);  // next round
        }
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        if (u < U) mma_frag(cur, d);
        const int pb = (base / step) & 1;  // this round's partial buffer: the next round writes the other one, the
                                           // one after that this one again, only past the next round's barrier
#pragma unroll
        for (int v = 0; v < 4; ++v) part[pb][warp][lane][v] = d[v];
        __syncthreads();
        if (threadIdx.x < DOWN_PAR * 32 && base + (threadIdx.x >> 5) < U) {
            const int pp = threadIdx.x >> 5;
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < DOWN_GROUPS; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[pb][pp * DOWN_GROUPS + j][lane][v];
            __nv_bfloat16(&y)[TILE][MAXM] = ybuf[base + pp];
            y[g][2 * t] = __float2bfloat16_rn(s[0]);
            y[g][2 * t + 1] = __float2bfloat16_rn(s[1]);
            y[g + 8][2 * t] = __float2bfloat16_rn(s[2]);
            y[g + 8][2 * t + 1] = __float2bfloat16_rn(s[3]);
        }
    }
    __syncthreads();  // the last round's outputs
    pdl_trigger();  // only the short epilogue remains; dependents still wait for our completion

    if (yout) {  // quill: per-slot outputs of the resident experts; moe_join / moe_combine finish the sum
        for (int i = threadIdx.x; i < TILE * M * TOPK; i += blockDim.x) {
            const int r = i % TILE, sl = i / TILE, n = sl / TOPK;
            const int uu = slot_u[sl];
            if (uu != 255 && (uu / DOWN_PAR) % nsplit == split) yout[size_t(sl) * H + tile * TILE + r] = __bfloat162float(ybuf[uu][r][n]);
        }
        return;
    }
    if (threadIdx.x < TILE * M) {
        const int r = threadIdx.x & (TILE - 1), n = threadIdx.x / TILE;
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const int sl = n * TOPK + k;
            s = __fadd_rn(s, __fmul_rn(ld_dep(wts + sl), __bfloat162float(ybuf[slot_u[sl]][r][n])));
        }
        sbuf[n][r] = bf16_round(s);
    }
    __syncthreads();

    if (threadIdx.x < TILE) {
        const int ch = tile * TILE + threadIdx.x;
        const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
        float ext[MAXM + 3];
        ext[0] = ld_dep(conv_state + ch);
        ext[1] = ld_dep(conv_state + H + ch);
        ext[2] = ld_dep(conv_state + 2 * H + ch);
#pragma unroll
        for (int m = 0; m < MAXM; ++m) ext[m + 3] = m < M ? sbuf[m][threadIdx.x] : 0.f;
        constexpr float inv_sqrt5 = 1.f / 2.2360679774997896f;  // torch divides by a scalar via its reciprocal
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m < M) {
                // same op order and roundings as model.static_conv in FP32 (bit-exact)
                float acc = __fmul_rn(cw.x, ext[m]);
                acc = __fadd_rn(acc, __fmul_rn(cw.y, ext[m + 1]));
                acc = __fadd_rn(acc, __fmul_rn(cw.z, ext[m + 2]));
                acc = __fadd_rn(acc, __fmul_rn(cw.w, ext[m + 3]));
                out[static_cast<size_t>(m) * H + ch] = __fmul_rn(__fadd_rn(acc, ext[m + 3]), inv_sqrt5);
                if (conv_hist) conv_hist[static_cast<size_t>(m) * H + ch] = ext[m + 3];  // for rollback
            }
        }
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int m = 1; m <= MAXM; ++m)  // constant indices keep ext[] in registers
                if (m == M) conv_state[j * H + ch] = ext[m + j];
    }
}

#include "kernels/moe/moe_q8.cuh"  // quill GSQ-RCO: int8 tensor-core kernels of the ggml experts

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("moe: ") + what);
}

// moe_up blocks per row of the grid (tiles per block: up_tpb)
int up_tpb(Format f) {
    static const int env = [] {
        const char* e = std::getenv("QUILL_UP_TPB");
        const int v = e ? std::atoi(e) : 0;
        return (v == 1 || v == 2 || v == 3 || v == 4 || v == 6) ? v : 0;
    }();
    return is_ggml(f) ? (env ? env : 4) : 1;
}

// quill GSQ-RCO: moe_down blocks per tile in the hybrid path (per-slot outputs): QUILL_DOWN_SPLIT=n splits a tile's
// rounds over n blocks. Off by default (measured slower end to end).
int down_splits(Format f, int M) {
    static const int env = [] {
        const char* e = std::getenv("QUILL_DOWN_SPLIT");
        return e ? std::max(1, std::min(8, std::atoi(e))) : 0;
    }();
    if (!is_ggml(f)) return 1;
    const int want = env ? env : 1;  // replay: 4 splits 131.3 vs 141.5 tok/s unsplit (more blocks, same bytes)
    return std::max(1, std::min(want, (M * TOPK + DOWN_PAR - 1) / DOWN_PAR));
}

// one instantiation per encoding
using UpKernel = decltype(&moe_up_kernel<0>);
using DownKernel = decltype(&moe_down_kernel<0>);
UpKernel up_kernel(Format f) {
    switch (f) {
        case Format::NVFP4: return moe_up_kernel<0>;
        case Format::MXFP8: return moe_up_kernel<1>;
        case Format::IQ1_S: return moe_up_kernel<int(Format::IQ1_S)>;
        case Format::IQ2_XXS: return moe_up_kernel<int(Format::IQ2_XXS)>;
        case Format::IQ2_XS: return moe_up_kernel<int(Format::IQ2_XS)>;
        case Format::IQ2_S: return moe_up_kernel<int(Format::IQ2_S)>;
        case Format::IQ3_XXS: return moe_up_kernel<int(Format::IQ3_XXS)>;
        case Format::IQ3_S: return moe_up_kernel<int(Format::IQ3_S)>;
        case Format::IQ4_NL: return moe_up_kernel<int(Format::IQ4_NL)>;
        case Format::Q2_0: return moe_up_kernel<int(Format::Q2_0)>;
    }
    throw std::invalid_argument("moe: unknown w13 encoding");
}
DownKernel down_kernel(Format f) {
    switch (f) {
        case Format::NVFP4: return moe_down_kernel<0>;
        case Format::MXFP8: return moe_down_kernel<1>;
        case Format::IQ1_S: return moe_down_kernel<int(Format::IQ1_S)>;
        case Format::IQ2_XXS: return moe_down_kernel<int(Format::IQ2_XXS)>;
        case Format::IQ2_XS: return moe_down_kernel<int(Format::IQ2_XS)>;
        case Format::IQ2_S: return moe_down_kernel<int(Format::IQ2_S)>;
        case Format::IQ3_XXS: return moe_down_kernel<int(Format::IQ3_XXS)>;
        case Format::IQ3_S: return moe_down_kernel<int(Format::IQ3_S)>;
        case Format::IQ4_NL: return moe_down_kernel<int(Format::IQ4_NL)>;
        case Format::Q2_0: return moe_down_kernel<int(Format::Q2_0)>;
    }
    throw std::invalid_argument("moe: unknown w2 encoding");
}

// Launch on `stream`; with pdl the kernel may start before its predecessor finishes
// (programmatic dependent launch, captured as a programmatic edge in CUDA graphs).
template <typename... Params, typename... Args>
void launch(void (*kernel)(Params...), dim3 grid, int threads, bool pdl, cudaStream_t stream, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 0;  // quill: sm_89 has no PDL
    (void)pdl;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...));
}

}  // namespace

void moe_up(const __nv_bfloat16* x, int M, const int* idx, const void* w13, const void* w13_scale,
            const float* w13_factor, Format fmt, __nv_bfloat16* out, bool pdl, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM, "M must be in 1..8");
    require(x && idx && w13 && out && (is_ggml(fmt) || w13_scale), "moe_up: null argument");
    require(fmt != Format::NVFP4 || w13_factor, "NVFP4 experts need a factor tensor");
    require(!is_ggml(fmt) || H % planes(fmt).qb == 0, "moe_up: the ggml block size must divide H");
    const bool nv = fmt == Format::NVFP4;
    const dim3 grid(2 * I / TILE / up_tpb(fmt), M * TOPK);
    launch(up_kernel(fmt), grid, UP_WARPS * 32, pdl, stream, x, idx, static_cast<const uint8_t*>(w13),
           static_cast<const uint8_t*>(w13_scale), nv ? w13_factor : nullptr, M, out, static_cast<const int*>(nullptr),
           static_cast<const unsigned long long*>(nullptr), 0LL, HostAssist{});
}

void moe_down(const __nv_bfloat16* act, int M, const int* idx, const float* wts, const void* w2,
              const void* w2_scale, const float* w2_factor, Format fmt, const float* conv_w, float* conv_state,
              float* out, float* conv_hist, bool pdl, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM, "M must be in 1..8");
    require(act && idx && wts && w2 && (is_ggml(fmt) || w2_scale) && conv_w && conv_state && out,
            "moe_down: null argument");
    require(fmt != Format::NVFP4 || w2_factor, "NVFP4 experts need a factor tensor");
    require(!is_ggml(fmt) || I % planes(fmt).qb == 0, "moe_down: the ggml block size must divide I");
    const bool nv = fmt == Format::NVFP4;
    launch(down_kernel(fmt), dim3(H / TILE), DOWN_WARPS * 32, pdl, stream, act, idx, wts,
           static_cast<const uint8_t*>(w2), static_cast<const uint8_t*>(w2_scale), nv ? w2_factor : nullptr, M, conv_w,
           conv_state, out, conv_hist, static_cast<const int*>(nullptr), static_cast<float*>(nullptr),
           static_cast<const unsigned long long*>(nullptr), 0LL, 0LL, HostAssist{});
}

// ---------------------------------------------------------------------------------- quill: hybrid MoE

namespace {

__device__ __forceinline__ unsigned ld_sys_u32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// One block: lists the (token, k) slots whose expert is not resident, copies them and the inputs into the
// mapped request and rings the doorbell; ctl (device) gets {seq, n} for moe_join.
// quill diagnostics (QUILL_JOIN_DBG): doorbell -> join start (GPU expert phase), join start -> ack (GPU waits)
__device__ int g_join_dbg_on;
__device__ unsigned long long g_join_bell;
__device__ unsigned long long g_join_acc[8];  // sum phase, sum wait, calls, calls waiting > 5 us, no-call visits
__device__ __forceinline__ unsigned long long join_gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}

__global__ void __launch_bounds__(256) moe_dispatch_kernel(const int* __restrict__ idx, const int* __restrict__ slot_map,
                                                         unsigned char* __restrict__ assist, float* __restrict__ wts,
                                                         const __nv_bfloat16* __restrict__ x, int M, int layer,
                                                         HybridExchange ex, unsigned* __restrict__ ctl,
                                                         unsigned* __restrict__ route_counts, int visit,
                                                         int* __restrict__ vtrace) {
    __shared__ int n_s;
    __shared__ int ent_slot[64], ent_exp[64];
    const int t = threadIdx.x;
    if (route_counts && t < M * TOPK) atomicAdd(route_counts + layer * 128 + idx[t], 1u);
    if (assist && t < 128) assist[t] = 0;  // quill: last call's GPU-assist flags
    __syncthreads();
    if (t == 0) {
        int n = 0;
        const float cut = ex.skip_below * float(TOPK);
        for (int m = 0; m < M; ++m) {
            float dropped = 0.f;
            for (int k = 0; k < TOPK; ++k) {
                const int sl = m * TOPK + k;
                const int e = idx[sl];
                if (slot_map[e] >= 0) continue;
                if (wts[sl] < cut) {  // lossy skip of a cold, low-weight expert
                    dropped += wts[sl];
                    wts[sl] = 0.f;
                    continue;
                }
                ent_slot[n] = sl, ent_exp[n] = e, ++n;
            }
            if (dropped > 0.f && ex.skip_renorm) {
                const float scale = float(TOPK) / fmaxf(float(TOPK) - dropped, 1e-6f);
                for (int k = 0; k < TOPK; ++k) wts[m * TOPK + k] *= scale;
            }
        }
        // quill: GPU assist: the first round(share * U) unique experts of the CPU list go to the GPU instead
        if (assist && (ex.assist_share > 0.f || ex.assist_min_tokens > 0) && n > 0) {
            int ue[64], uc[64], U = 0;
            for (int i = 0; i < n; ++i) {
                int j = 0;
                while (j < U && ue[j] != ent_exp[i]) ++j;
                if (j == U) ue[U] = ent_exp[i], uc[U++] = 0;
                ++uc[j];
            }
            int g = 0;
            if (ex.assist_min_tokens > 0) {  // quill: every miss used by >= assist_min_tokens rows (CPU compute-heavy)
                for (int j = 0; j < U; ++j)
                    if (uc[j] >= ex.assist_min_tokens) ue[g] = ue[j], uc[g] = uc[j], ++g;
            } else {
                g = U >= ex.assist_min ? int(ex.assist_share * float(U) + 0.5f) : 0;
                g = min(g, U - 1);
                if (ex.assist_by_tokens)  // quill: the misses with the most rows first
                    for (int a2 = 0; a2 < g; ++a2) {
                        int b = a2;
                        for (int j = a2 + 1; j < U; ++j) b = uc[j] > uc[b] ? j : b;
                        const int te = ue[a2], tc = uc[a2];
                        ue[a2] = ue[b], uc[a2] = uc[b], ue[b] = te, uc[b] = tc;
                    }
            }
            if (g > 0) {
                for (int j = 0; j < g; ++j) assist[ue[j]] = 1;
                int k = 0;
                for (int i = 0; i < n; ++i)
                    if (!assist[ent_exp[i]]) ent_slot[k] = ent_slot[i], ent_exp[k] = ent_exp[i], ++k;
                n = k;
            }
        }
        n_s = n;
    }
    __syncthreads();
    const int n = n_s;
    if (vtrace) {  // quill diagnostics (QUILL_TIER_TRACE): every (row, k) slot's expert and residency
        if (t == 0) vtrace[0] = layer, vtrace[1] = n, vtrace[2] = M, vtrace[3] = visit;
        for (int i = t; i < M * TOPK; i += blockDim.x) {
            const int e = idx[i];
            vtrace[4 + i] = (e << 1) | (slot_map[e] >= 0 ? 1 : 0);
        }
    }
    if (n == 0) {
        if (t == 0) ctl[1] = 0;
        return;
    }
    if (t < n) ex.req_slot[t] = ent_slot[t], ex.req_expert[t] = ent_exp[t];
    const uint4* xs = reinterpret_cast<const uint4*>(x);
    uint4* xd = reinterpret_cast<uint4*>(ex.req_x);
    for (int i = t; i < M * H / 8; i += blockDim.x) xd[i] = xs[i];
    if (t == 0)
        ex.req_hdr[1] = unsigned(layer), ex.req_hdr[2] = unsigned(M), ex.req_hdr[3] = unsigned(n), ex.req_hdr[4] = unsigned(visit);
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        const unsigned seq = ctl[0] + 1;
        ctl[0] = seq;
        ctl[1] = unsigned(n);
        __threadfence_system();
        *reinterpret_cast<volatile unsigned*>(ex.req_hdr) = seq;  // doorbell
        __threadfence_system();
        if (g_join_dbg_on) g_join_bell = join_gtimer();
    }
}

// quill: one 4-byte L2-only load per 32-byte sector of every region (4 independent loads in flight per step)
__global__ void __launch_bounds__(256) l2_prefetch_kernel(L2Prefetch r, const unsigned* __restrict__ ctl,
                                                          const unsigned* resp_ack) {
    // only while the join will wait: this visit called the CPU tier and its ack is not in yet (one PCIe read
    // per block)
    __shared__ int skip;
    if (threadIdx.x == 0) {
        const unsigned n = *reinterpret_cast<const volatile unsigned*>(ctl + 1);
        skip = n == 0 || ld_sys_u32(resp_ack) == *reinterpret_cast<const volatile unsigned*>(ctl);
    }
    __syncthreads();
    if (skip) return;
    unsigned acc = 0;
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x, nt = size_t(gridDim.x) * blockDim.x;
    for (int i = 0; i < r.count; ++i) {
        const char* p = static_cast<const char*>(r.p[i]);
        const size_t sectors = r.n[i] / 32;
        size_t s = tid;
        for (; s + 3 * nt < sectors; s += 4 * nt) {
            unsigned v0, v1, v2, v3;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v0) : "l"(p + s * 32));
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v1) : "l"(p + (s + nt) * 32));
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v2) : "l"(p + (s + 2 * nt) * 32));
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v3) : "l"(p + (s + 3 * nt) * 32));
            acc ^= v0 ^ v1 ^ v2 ^ v3;
        }
        for (; s < sectors; s += nt) {
            unsigned v;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p + s * 32));
            acc ^= v;
        }
    }
    if (acc == 0x9e3779b9u && r.sink) *r.sink = acc;
}

// Waits for the CPU tier's ack, then copies its outputs into yout at their slots.
__global__ void __launch_bounds__(256) moe_join_kernel(HybridExchange ex, const unsigned* __restrict__ ctl,
                                                     float* __restrict__ yout) {
    __shared__ int n_s;
    __shared__ int slots[64];
    const int t = threadIdx.x;
    if (t == 0) {
        const int n = int(ctl[1]);
        n_s = n;
        if (n > 0) {
            const unsigned seq = ctl[0];
            const long long t0 = clock64();
            const unsigned long long tj = g_join_dbg_on ? join_gtimer() : 0ull;
            while (ld_sys_u32(ex.resp_ack) != seq) {
                if (clock64() - t0 > 25000000000ll) {  // ~10 s: the CPU tier is gone; flag it, do not hang
                    atomicAdd(const_cast<unsigned*>(ctl) + 2, 1u);
                    break;
                }
            }
            if (g_join_dbg_on) {
                const unsigned long long ta = join_gtimer();
                g_join_acc[0] += tj - g_join_bell, g_join_acc[1] += ta - tj, g_join_acc[2] += 1;
                if (ta - tj > 5000) g_join_acc[3] += 1;
            }
        } else if (g_join_dbg_on) {
            g_join_acc[4] += 1;
        }
    }
    __syncthreads();
    const int n = n_s;
    if (n == 0) return;
    if (t < n) slots[t] = ex.req_slot[t];
    __syncthreads();
    for (int i = t; i < n * (H / 4); i += blockDim.x) {
        const int e = i / (H / 4), c = (i % (H / 4)) * 4;
        const float4 v = __ldcv(reinterpret_cast<const float4*>(ex.resp_y + size_t(e) * H + c));
        *reinterpret_cast<float4*>(yout + size_t(slots[e]) * H + c) = v;
    }
}

// Weighted sum in slot order (per-expert outputs already BF16), BF16 round, post-MLP conv + state (moe_down's
// epilogue, unchanged arithmetic).
__global__ void __launch_bounds__(256) moe_combine_kernel(const float* __restrict__ y, const float* __restrict__ wts, int M,
                                                        const float* __restrict__ conv_w, float* __restrict__ conv_state,
                                                        float* __restrict__ out, float* __restrict__ conv_hist) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= H) return;
    float ext[MAXM + 3];
    ext[0] = conv_state[ch];
    ext[1] = conv_state[H + ch];
    ext[2] = conv_state[2 * H + ch];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        float s = 0.f;
        if (m < M) {
#pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                const int sl = m * TOPK + k;
                s = __fadd_rn(s, __fmul_rn(wts[sl], y[size_t(sl) * H + ch]));
            }
        }
        ext[m + 3] = m < M ? bf16_round(s) : 0.f;
    }
    const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
    constexpr float inv_sqrt5 = 1.f / 2.2360679774997896f;
#pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        if (m < M) {
            float acc = __fmul_rn(cw.x, ext[m]);
            acc = __fadd_rn(acc, __fmul_rn(cw.y, ext[m + 1]));
            acc = __fadd_rn(acc, __fmul_rn(cw.z, ext[m + 2]));
            acc = __fadd_rn(acc, __fmul_rn(cw.w, ext[m + 3]));
            out[static_cast<size_t>(m) * H + ch] = __fmul_rn(__fadd_rn(acc, ext[m + 3]), inv_sqrt5);
            if (conv_hist) conv_hist[static_cast<size_t>(m) * H + ch] = ext[m + 3];
        }
    }
#pragma unroll
    for (int j = 0; j < 3; ++j)
#pragma unroll
        for (int m = 1; m <= MAXM; ++m)
            if (m == M) conv_state[j * H + ch] = ext[m + j];
}

}  // namespace

void join_debug(bool enable, bool report) {
    if (report) {
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned long long h[8];
        CUDA_CHECK(cudaMemcpyFromSymbol(h, g_join_acc, sizeof(h)));
        const double n = double(h[2] ? h[2] : 1);
        std::fprintf(stderr, "[join dbg] calls %llu (+ %llu visits without CPU work): doorbell -> join %.1f us, GPU wait for the CPU %.1f us mean (%.0f%% of calls wait > 5 us); total wait %.1f ms\n",
                     h[2], h[4], h[0] / n / 1e3, h[1] / n / 1e3, 100.0 * h[3] / n, h[1] / 1e6);
    }
    const int v = enable ? 1 : 0;
    CUDA_CHECK(cudaMemcpyToSymbol(g_join_dbg_on, &v, sizeof(v)));
    if (enable) {
        unsigned long long z[8] = {};
        CUDA_CHECK(cudaMemcpyToSymbol(g_join_acc, z, sizeof(z)));
    }
}

void quant_rows(const __nv_bfloat16* x, int rows, int K, std::int8_t* q, float* s, cudaStream_t stream) {
    require(K % 32 == 0 && rows >= 0, "quant_rows: K must be a multiple of 32");
    const int n = rows * (K / 32);
    if (n > 0) quant_rows_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, rows, K, q, s);
    CUDA_CHECK(cudaGetLastError());
}

void moe_up_q8(const std::int8_t* xq, const float* xs, int M, const int* idx, const void* w13, Format fmt,
               __nv_bfloat16* out, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM && is_ggml(fmt), "moe_up_q8: M in 1..8, ggml format");
    launch(up_q8_kernel(fmt), dim3(2 * I / TILE, M * TOPK), UP_WARPS * 32, false, stream, xq, xs, idx,
           static_cast<const uint8_t*>(w13), M, out, static_cast<const int*>(nullptr),
           static_cast<const unsigned long long*>(nullptr));
}

void moe_down_q8(const std::int8_t* aq, const float* as, int M, const int* idx, const float* wts, const void* w2,
                 Format fmt, const float* conv_w, float* conv_state, float* out, float* conv_hist, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM && is_ggml(fmt), "moe_down_q8: M in 1..8, ggml format");
    launch(down_q8_kernel(fmt), dim3(H / TILE), DOWN_WARPS * 32, false, stream, aq, as, idx, wts,
           static_cast<const uint8_t*>(w2), M, conv_w, conv_state, out, conv_hist, static_cast<const int*>(nullptr),
           static_cast<float*>(nullptr), static_cast<const unsigned long long*>(nullptr), 0LL);
}

void hybrid_moe(const HybridArgs& a, cudaStream_t stream) {
    require(a.M >= 1 && a.M <= MAXM, "hybrid_moe: M must be in 1..8");
    const bool nv = a.t13 == Format::NVFP4;
    const bool assist = nv && a.assist && a.ex.assist_share > 0.f;  // quill: GPU zero-copy assist
    HostAssist hu = a.host_up, hd = a.host_down;
    hu.flags = hd.flags = assist ? a.assist : nullptr;
    moe_dispatch_kernel<<<1, 256, 0, stream>>>(a.idx, a.slot_map, assist ? a.assist : nullptr, const_cast<float*>(a.wts),
                                               a.x, a.M, a.layer, a.ex, a.ctl, a.route_counts, a.visit, a.vtrace);
    const dim3 grid(2 * I / TILE, a.M * TOPK);  // q8 kernels: one tile per block
    const dim3 grid_up(2 * I / TILE / up_tpb(a.t13), a.M * TOPK);
    // quill GSQ-RCO: QUILL_XQ_Q8=1 runs the ggml experts on int8 tensor cores (activations quantised per 32 values);
    // off by default: measured slower than the bf16-decode kernels (each quad loads one chunk's fields 4 times)
    static const bool xq_q8 = std::getenv("QUILL_XQ_Q8") != nullptr;
    const bool q8_up = is_ggml(a.t13) && a.xq && xq_q8, q8_down = is_ggml(a.t2) && a.aq && xq_q8;
    if (q8_up) {
        quant_rows_kernel<<<(a.M * (H / 32) + 255) / 256, 256, 0, stream>>>(a.x, a.M, H, a.xq, a.xs);
        launch(up_q8_kernel(a.t13), grid, UP_WARPS * 32, false, stream, static_cast<const int8_t*>(a.xq),
               static_cast<const float*>(a.xs), a.idx, static_cast<const uint8_t*>(a.w13), a.M, a.act, a.slot_map,
               a.slot_ptr);
    } else {
        launch(up_kernel(a.t13), grid_up, UP_WARPS * 32, false, stream, a.x, a.idx, static_cast<const uint8_t*>(a.w13),
               static_cast<const uint8_t*>(a.w13_scale), nv ? a.w13_factor : nullptr, a.M, a.act, a.slot_map, a.slot_ptr,
               a.off13s, hu);
    }
    if (q8_down) {
        quant_rows_kernel<<<(a.M * TOPK * (I / 32) + 255) / 256, 256, 0, stream>>>(a.act, a.M * TOPK, I, a.aq, a.as);
        launch(down_q8_kernel(a.t2), dim3(H / TILE), DOWN_WARPS * 32, false, stream, static_cast<const int8_t*>(a.aq),
               static_cast<const float*>(a.as), a.idx, a.wts, static_cast<const uint8_t*>(a.w2), a.M, a.conv_w,
               a.conv_state, a.out, a.conv_hist, a.slot_map, a.y, a.slot_ptr, a.off2);
    } else {
        launch(down_kernel(a.t2), dim3(H / TILE, down_splits(a.t2, a.M)), DOWN_WARPS * 32, false, stream, a.act, a.idx, a.wts,
               static_cast<const uint8_t*>(a.w2), static_cast<const uint8_t*>(a.w2_scale),
               a.t2 == Format::NVFP4 ? a.w2_factor : nullptr, a.M, a.conv_w, a.conv_state, a.out, a.conv_hist,
               a.slot_map, a.y, a.slot_ptr, a.off2, a.off2s, hd);
    }
    if (a.pf.count > 0 && a.pf_stream && a.pf_event) {  // quill: fork the L2 prefetch beside the join
        CUDA_CHECK(cudaEventRecord(a.pf_event, stream));
        CUDA_CHECK(cudaStreamWaitEvent(a.pf_stream, a.pf_event, 0));
        l2_prefetch_kernel<<<48, 256, 0, a.pf_stream>>>(a.pf, a.ctl, a.ex.resp_ack);
    }
    moe_join_kernel<<<1, 256, 0, stream>>>(a.ex, a.ctl, a.y);
    moe_combine_kernel<<<(H + 255) / 256, 256, 0, stream>>>(a.y, a.wts, a.M, a.conv_w, a.conv_state, a.out, a.conv_hist);
    CUDA_CHECK(cudaGetLastError());
}


}  // namespace ingine::kernels::moe
