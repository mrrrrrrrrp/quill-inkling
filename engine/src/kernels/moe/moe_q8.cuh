// quill GSQ-RCO: routed-expert decode kernels for the planar ggml i-quants (xq.h) on int8 tensor cores.
// Included by moe.cu inside its anonymous namespace (uses its constants, loads and helpers).
//
// The bf16 kernels above decode every weight to bf16 for mma.m16n8k16.bf16: for 2-4 bit codebook weights that costs
// about as many instructions per weight as NVFP4 and leaves the kernel issue-bound. Here, as in llama.cpp's mmvq /
// mmq, the activations are quantised to int8 per 32 values once per call (quant_rows), each weight chunk is decoded
// to int8 lanes (grid bytes with their signs: two instructions per four weights) and one mma.m16n8k32.s8 covers a
// whole 32-column chunk, which is exactly one ggml sub-block: its int32 sums are scaled by the sub-block scale and
// the activation scale in fp32. IQ2_XS / IQ2_S carry one scale per 16 columns: two m16n8k16.s8 per chunk.
//
// Fragment layout (m16n8k32 s8): lane (g = lane / 4, t = lane % 4) holds the weights of rows g and g + 8 at chunk
// columns 4t..4t+3 (a0, a1) and 16+4t..16+4t+3 (a2, a3), the activations of token g at the same columns (b0, b1),
// and gets the int32 sums of rows g / g + 8 for tokens 2t / 2t + 1. So the 4 lanes of a quad decode one chunk-row
// together, 8 weights each; a warp covers 4 chunks (128 columns) of 16 rows, as the bf16 kernels do.

namespace q8 {

__device__ __forceinline__ void mma_s8_k32(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                           uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_s8_k16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

// 4 sign bits -> byte mask (0xff where set); signed bytes = (g ^ m) - m
__device__ __forceinline__ uint32_t sign_bytes(uint32_t s4) { return ((s4 * 0x00204081u) & 0x01010101u) * 0xffu; }
__device__ __forceinline__ uint32_t apply_signs(uint32_t g, uint32_t s4) {
    const uint32_t m = sign_bytes(s4);
    return __vsub4(g ^ m, m);
}

// The raw fields one lane needs for one chunk-row.
struct Raw {
    uint32_t d = 0;     // f16 bits of the block scale
    uint32_t q0 = 0, q1 = 0;  // codes (layout per type)
    uint32_t a = 0;     // signs / scale+signs / qh word
    uint32_t h = 0;     // qh byte
    uint32_t s = 0;     // scale byte / nibble
};

// Lane t's fields of chunk c of row `row` of a planar [R, K] matrix.
template <XType T, int R, int K>
__device__ __forceinline__ Raw load(const uint8_t* mat, size_t row, int c, int t, std::uint64_t pol) {
    constexpr XPlanes P = planes(T);
    constexpr int NB = K / P.qb, SUB = P.qb / 32;
    const int b = c / SUB, j = c % SUB;
    const size_t blk = row * NB + b;
    const uint8_t* p0 = mat + plane_offset(T, R, K, 0) + blk * P.pb[0];
    Raw r;
    r.d = xq::ld_u16(mat + 2 * blk, pol);
    if constexpr (T == XType::IQ1_S) {
        r.q0 = xq::ld_u32(p0 + 4 * j, pol);
        r.a = xq::ld_u16(mat + plane_offset(T, R, K, 1) + blk * P.pb[1] + 2 * j, pol);
    } else if constexpr (T == XType::IQ2_XXS || T == XType::IQ2_XS || T == XType::IQ3_XXS || T == XType::IQ3_S) {
        const uint2 q = xq::ld_u64(p0 + 8 * j, pol);
        r.q0 = q.x, r.q1 = q.y;
        if constexpr (T == XType::IQ2_XS) r.s = xq::ld_u8(mat + plane_offset(T, R, K, 1) + blk * P.pb[1] + j, pol);
        if constexpr (T == XType::IQ3_XXS) r.a = xq::ld_u32(mat + plane_offset(T, R, K, 1) + blk * P.pb[1] + 4 * j, pol);
        if constexpr (T == XType::IQ3_S) {
            r.a = xq::ld_u32(mat + plane_offset(T, R, K, 1) + blk * P.pb[1] + 4 * j, pol);
            r.h = xq::ld_u8(mat + plane_offset(T, R, K, 2) + blk * P.pb[2] + j, pol);
            r.s = (xq::ld_u8(mat + plane_offset(T, R, K, 3) + blk * P.pb[3] + j / 2, pol) >> (4 * (j & 1))) & 15u;
        }
    } else if constexpr (T == XType::IQ2_S) {
        r.q0 = xq::ld_u32(p0 + 4 * j, pol);
        r.a = xq::ld_u32(mat + plane_offset(T, R, K, 1) + blk * P.pb[1] + 4 * j, pol);
        r.h = xq::ld_u8(mat + plane_offset(T, R, K, 2) + blk * P.pb[2] + j, pol);
        r.s = xq::ld_u8(mat + plane_offset(T, R, K, 3) + blk * P.pb[3] + j, pol);
    } else if constexpr (T == XType::IQ4_NL) {
        r.q0 = xq::ld_u32(p0 + 4 * t, pol);  // bytes 4t..4t+3: low nibbles = columns 4t.., high = 16+4t..
    } else if constexpr (T == XType::Q2_0) {
        const uint2 q = xq::ld_u64(p0 + 8 * j, pol);
        r.q0 = q.x, r.q1 = q.y;
    }
    return r;
}

struct A8 {
    uint32_t lo = 0, hi = 0;  // int8 x4: columns 4t..4t+3, 16+4t..16+4t+3
    float s0 = 0.f, s1 = 0.f; // scale of lo / hi (equal unless the type has two scales per chunk)
};

template <XType T>
constexpr bool two_scales() { return T == XType::IQ2_XS || T == XType::IQ2_S; }

template <XType T>
__device__ __forceinline__ A8 decode(const Raw& r, int t, const void* grid) {
    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(r.d)));
    const int hs = 4 * (t & 1);  // nibble of a group's 8 sign bits that covers this lane's 4 columns
    const int l1 = t >> 1, l2 = 2 + (t >> 1);  // 8-column groups of lo / hi
    A8 o;
    if constexpr (T == XType::IQ1_S) {
        const uint32_t* g32 = static_cast<const uint32_t*>(grid);
        const uint32_t qh = r.a;
        const uint32_t i1 = ((r.q0 >> (8 * l1)) & 0xffu) | (((qh >> (3 * l1)) & 7u) << 8);
        const uint32_t i2 = ((r.q0 >> (8 * l2)) & 0xffu) | (((qh >> (3 * l2)) & 7u) << 8);
        const uint32_t dl = qh & 0x8000u ? 0xffffffffu : 0x01010101u;  // delta sign, in units of 1/8
        o.lo = __vadd4((g32[2 * i1 + (t & 1)] << 3) & 0xf8f8f8f8u, dl);
        o.hi = __vadd4((g32[2 * i2 + (t & 1)] << 3) & 0xf8f8f8f8u, dl);
        o.s0 = o.s1 = d * float(2 * ((qh >> 12) & 7) + 1) * 0.125f;
    } else if constexpr (T == XType::IQ2_XXS) {
        const uint32_t* g32 = static_cast<const uint32_t*>(grid);
        const uint32_t i1 = (r.q0 >> (8 * l1)) & 0xffu, i2 = (r.q0 >> (8 * l2)) & 0xffu;
        o.lo = apply_signs(g32[2 * i1 + (t & 1)], (xq::ksign((r.q1 >> (7 * l1)) & 127u) >> hs) & 15u);
        o.hi = apply_signs(g32[2 * i2 + (t & 1)], (xq::ksign((r.q1 >> (7 * l2)) & 127u) >> hs) & 15u);
        o.s0 = o.s1 = d * (0.5f + float(r.q1 >> 28)) * 0.25f;
    } else if constexpr (T == XType::IQ2_XS) {
        const uint32_t* g32 = static_cast<const uint32_t*>(grid);
        const uint32_t v1 = (r.q0 >> (16 * (l1 & 1))) & 0xffffu, v2 = (r.q1 >> (16 * (l2 & 1))) & 0xffffu;
        o.lo = apply_signs(g32[2 * (v1 & 511u) + (t & 1)], (xq::ksign(v1 >> 9) >> hs) & 15u);
        o.hi = apply_signs(g32[2 * (v2 & 511u) + (t & 1)], (xq::ksign(v2 >> 9) >> hs) & 15u);
        o.s0 = d * (0.5f + float(r.s & 15u)) * 0.25f, o.s1 = d * (0.5f + float(r.s >> 4)) * 0.25f;
    } else if constexpr (T == XType::IQ2_S) {
        const uint32_t* g32 = static_cast<const uint32_t*>(grid);
        const uint32_t i1 = ((r.q0 >> (8 * l1)) & 0xffu) | ((r.h << (8 - 2 * l1)) & 0x300u);
        const uint32_t i2 = ((r.q0 >> (8 * l2)) & 0xffu) | ((r.h << (8 - 2 * l2)) & 0x300u);
        o.lo = apply_signs(g32[2 * i1 + (t & 1)], (r.a >> (4 * t)) & 15u);
        o.hi = apply_signs(g32[2 * i2 + (t & 1)], (r.a >> (16 + 4 * t)) & 15u);
        o.s0 = d * (0.5f + float(r.s & 15u)) * 0.25f, o.s1 = d * (0.5f + float(r.s >> 4)) * 0.25f;
    } else if constexpr (T == XType::IQ3_XXS) {
        const uint32_t* g32 = static_cast<const uint32_t*>(grid);
        // grid entries e = t (columns 4t..) and 4 + t (16+4t..): code byte t of each half of q
        o.lo = apply_signs(g32[(r.q0 >> (8 * t)) & 0xffu], (xq::ksign((r.a >> (7 * l1)) & 127u) >> hs) & 15u);
        o.hi = apply_signs(g32[(r.q1 >> (8 * t)) & 0xffu], (xq::ksign((r.a >> (7 * l2)) & 127u) >> hs) & 15u);
        o.s0 = o.s1 = d * (0.5f + float(r.a >> 28)) * 0.5f;
    } else if constexpr (T == XType::IQ3_S) {
        const uint32_t* g32 = static_cast<const uint32_t*>(grid);
        const uint32_t i1 = ((r.q0 >> (8 * t)) & 0xffu) | (((r.h >> t) & 1u) << 8);
        const uint32_t i2 = ((r.q1 >> (8 * t)) & 0xffu) | (((r.h >> (4 + t)) & 1u) << 8);
        o.lo = apply_signs(g32[i1], (r.a >> (4 * t)) & 15u);
        o.hi = apply_signs(g32[i2], (r.a >> (16 + 4 * t)) & 15u);
        o.s0 = o.s1 = d * float(1 + 2 * int(r.s));
    } else if constexpr (T == XType::IQ4_NL) {
        xq::iq4nl_lookup(r.q0, o.lo, o.hi);
        o.s0 = o.s1 = d;
    } else if constexpr (T == XType::Q2_0) {
        auto expand = [](uint32_t v) {  // 4 2-bit codes -> 4 bytes code - 1
            return __vsub4((v | (v << 6) | (v << 12) | (v << 18)) & 0x03030303u, 0x01010101u);
        };
        o.lo = expand((r.q0 >> (8 * t)) & 0xffu);
        o.hi = expand((r.q1 >> (8 * t)) & 0xffu);
        o.s0 = o.s1 = d;
    }
    return o;
}

// The activations of token g for chunk c (int8, columns 4t.. and 16+4t..), zero when xrow is null.
struct B8 {
    uint32_t b0 = 0, b1 = 0;
    float s = 0.f;
};
template <int K>
__device__ __forceinline__ B8 load_b(const int8_t* xrow, const float* xsrow, int c, int t) {
    B8 b;
    if (xrow) {
        b.b0 = static_cast<uint32_t>(ld_dep(reinterpret_cast<const int*>(xrow + 32 * c + 4 * t)));
        b.b1 = static_cast<uint32_t>(ld_dep(reinterpret_cast<const int*>(xrow + 32 * c + 16 + 4 * t)));
        b.s = ld_dep(xsrow + c);
    }
    return b;
}

// One chunk for rows g, g + 8 (ra, rb) against the 8 tokens' activations: accumulate into acc (rows g / g + 8 x
// tokens 2t / 2t + 1, the bf16 kernels' accumulator layout).
template <XType T>
__device__ __forceinline__ void chunk_mma(const A8& ra, const A8& rb, const B8& x, int t, float (&acc)[4]) {
    // the activation scales of tokens 2t, 2t + 1 (held by lanes 8t and 8t + 4)
    const float xa = __shfl_sync(0xffffffffu, x.s, 8 * t), xb = __shfl_sync(0xffffffffu, x.s, 8 * t + 4);
    if constexpr (two_scales<T>()) {
        int dl[4] = {0, 0, 0, 0}, dh[4] = {0, 0, 0, 0};
        mma_s8_k16(dl, ra.lo, rb.lo, x.b0);
        mma_s8_k16(dh, ra.hi, rb.hi, x.b1);
        acc[0] += (float(dl[0]) * ra.s0 + float(dh[0]) * ra.s1) * xa;
        acc[1] += (float(dl[1]) * ra.s0 + float(dh[1]) * ra.s1) * xb;
        acc[2] += (float(dl[2]) * rb.s0 + float(dh[2]) * rb.s1) * xa;
        acc[3] += (float(dl[3]) * rb.s0 + float(dh[3]) * rb.s1) * xb;
    } else {
        int dd[4] = {0, 0, 0, 0};
        mma_s8_k32(dd, ra.lo, rb.lo, ra.hi, rb.hi, x.b0, x.b1);
        acc[0] += float(dd[0]) * (ra.s0 * xa);
        acc[1] += float(dd[1]) * (ra.s0 * xb);
        acc[2] += float(dd[2]) * (rb.s0 * xa);
        acc[3] += float(dd[3]) * (rb.s0 * xb);
    }
}

}  // namespace q8

// rows x K bf16 -> int8 per 32 values (round to nearest, scale amax / 127) + fp32 scales [rows][K / 32]
__global__ void __launch_bounds__(256) quant_rows_kernel(const __nv_bfloat16* __restrict__ x, int rows, int K,
                                                         int8_t* __restrict__ q, float* __restrict__ s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int per = K / 32;
    if (i >= rows * per) return;
    const int r = i / per, c = i % per;
    const uint4* src = reinterpret_cast<const uint4*>(x + size_t(r) * K + 32 * c);
    float v[32];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 w = ld_dep(src + k);
        const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            v[8 * k + 2 * h] = __uint_as_float(ws[h] << 16);
            v[8 * k + 2 * h + 1] = __uint_as_float(ws[h] & 0xffff0000u);
        }
    }
    float am = 0.f;
#pragma unroll
    for (int k = 0; k < 32; ++k) am = fmaxf(am, fabsf(v[k]));
    const float inv = am > 0.f ? 127.f / am : 0.f;
    uint32_t packed[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t p = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) p |= (uint32_t(__float2int_rn(v[4 * k + b] * inv)) & 0xffu) << (8 * b);
        packed[k] = p;
    }
    uint4* dst = reinterpret_cast<uint4*>(q + size_t(r) * K + 32 * c);
    dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    s[size_t(r) * per + c] = am / 127.f;
}

// moe_up for ggml w13: as moe_up_kernel, int8 activations xq [M, H] + xs [M, H / 32]
template <int FMT>
__global__ void __launch_bounds__(UP_WARPS * 32)
moe_up_q8_kernel(const int8_t* __restrict__ xq, const float* __restrict__ xs, const int* __restrict__ idx,
                 const uint8_t* __restrict__ w, int M, __nv_bfloat16* __restrict__ out, const int* __restrict__ slot_map,
                 const unsigned long long* __restrict__ slot_ptr) {
    constexpr XType T = XType(FMT);
    constexpr int K = H, R = 2 * I, KC = K / 32;
    constexpr size_t MB = matrix_bytes(T, R, K);
    __shared__ float red[UP_WARPS][32][4];
    __shared__ float tile_out[TILE][MAXM + 1];
    constexpr int GRID_BYTES = xq::grid_bytes<T>();
    __shared__ __align__(16) unsigned char grid_smem[GRID_BYTES > 0 ? GRID_BYTES : 16];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x, slot = blockIdx.y;
    const int nslots = M * TOPK;
    pdl_wait();
    pdl_trigger();
    const int lo = lane < nslots ? ld_dep(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? ld_dep(idx + lane + 32) : -1;
    const int e = ld_dep(idx + slot);
    const uint64_t mask = slot_mask(e, lo, hi);
    if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;
    const int es = slot_map ? slot_map[e] : e;
    if (es < 0) return;
    if constexpr (GRID_BYTES > 0) {
        xq::load_grid<T>(grid_smem, threadIdx.x, blockDim.x);
        __syncthreads();
    }
    const void* grid = GRID_BYTES > 0 ? static_cast<const void*>(grid_smem) : nullptr;
    const uint8_t* mat = slot_ptr ? reinterpret_cast<const uint8_t*>(slot_ptr[es]) : w + size_t(es) * MB;
    const size_t rin = size_t(tile) * TILE + g;
    const bool on = g < M && ((mask >> (8 * g)) & 0xffu);
    const int8_t* xrow = on ? xq + size_t(g) * K : nullptr;
    const float* xsrow = xs + size_t(g) * KC;
    const std::uint64_t pol = l2::policy<WEIGHT_L2>();

    q8::Raw ra[4], rb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ra[j] = q8::load<T, R, K>(mat, rin, 4 * warp + j, t, pol);
        rb[j] = q8::load<T, R, K>(mat, rin + 8, 4 * warp + j, t, pol);
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const q8::B8 x = q8::load_b<K>(xrow, xsrow, 4 * warp + j, t);
        q8::chunk_mma<T>(q8::decode<T>(ra[j], t, grid), q8::decode<T>(rb[j], t, grid), x, t, acc);
    }

#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = acc[v];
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
        const int p = threadIdx.x & 7, n = threadIdx.x >> 3;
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

// moe_down for ggml w2: as moe_down_kernel, int8 activations aq [M * 8, I] + as [M * 8, I / 32]
template <int FMT>
__global__ void __launch_bounds__(DOWN_WARPS * 32)
moe_down_q8_kernel(const int8_t* __restrict__ aq, const float* __restrict__ as, const int* __restrict__ idx,
                   const float* __restrict__ wts, const uint8_t* __restrict__ w, int M, const float* __restrict__ conv_w,
                   float* __restrict__ conv_state, float* __restrict__ out, float* __restrict__ conv_hist,
                   const int* __restrict__ slot_map, float* __restrict__ yout, const unsigned long long* __restrict__ slot_ptr,
                   long long off_w) {
    constexpr XType T = XType(FMT);
    constexpr int K = I, R = H, KC = K / 32;
    constexpr size_t MB = matrix_bytes(T, R, K);
    __shared__ float part[DOWN_WARPS][32][4];
    __shared__ float ybuf[TOPK * MAXM][TILE][MAXM];
    __shared__ int uexp[TOPK * MAXM];
    __shared__ unsigned long long umask[TOPK * MAXM];
    __shared__ uint8_t slot_u[TOPK * MAXM];
    __shared__ int nuniq;
    __shared__ float sbuf[MAXM][TILE];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = M * TOPK;

    if (warp == 0) {
        const int lo = lane < nslots ? ld_dep(idx + lane) : -1;
        const int hi = lane + 32 < nslots ? ld_dep(idx + lane + 32) : -1;
        uint64_t remaining = nslots == 64 ? ~0ull : ((1ull << nslots) - 1);
        int u = 0;
        for (; remaining;) {
            const int s = __ffsll(static_cast<long long>(remaining)) - 1;
            const int e = __shfl_sync(0xffffffffu, s < 32 ? lo : hi, s & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            remaining &= ~mask;
            const int es = slot_map ? slot_map[e] : e;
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
    const int p = warp / DOWN_GROUPS, c0 = 4 * (warp % DOWN_GROUPS);
    const std::uint64_t pol = l2::policy<WEIGHT_L2>();
    const void* grid = xq::grid_global<T>();
    const size_t rin = size_t(tile) * TILE + g;
    auto mat_of = [&](int u) {
        const int es = uexp[u];
        return slot_ptr ? reinterpret_cast<const uint8_t*>(slot_ptr[es]) + off_w : w + size_t(es) * MB;
    };
    auto arow = [&](int u, const float*& srow) -> const int8_t* {
        const uint32_t kmask = g < M ? uint32_t(umask[u] >> (8 * g)) & 0xffu : 0u;
        if (!kmask) return nullptr;
        const size_t r = static_cast<size_t>(g) * TOPK + (__ffs(kmask) - 1);
        srow = as + r * KC;
        return aq + r * K;
    };

    q8::Raw na[4], nb[4];
    if (p < U) {
        const uint8_t* mat = mat_of(p);
#pragma unroll
        for (int j = 0; j < 4; ++j) na[j] = q8::load<T, R, K>(mat, rin, c0 + j, t, pol), nb[j] = q8::load<T, R, K>(mat, rin + 8, c0 + j, t, pol);
    }
    pdl_wait();
#pragma unroll 1
    for (int base = 0; base < U; base += DOWN_PAR) {
        const int u = base + p;
        q8::Raw ca[4], cb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) ca[j] = na[j], cb[j] = nb[j];
        if (u + DOWN_PAR < U) {  // next round's weights in flight under this round's work
            const uint8_t* mat = mat_of(u + DOWN_PAR);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                na[j] = q8::load<T, R, K>(mat, rin, c0 + j, t, pol), nb[j] = q8::load<T, R, K>(mat, rin + 8, c0 + j, t, pol);
        }
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        if (u < U) {
            const float* srow = nullptr;
            const int8_t* xr = arow(u, srow);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const q8::B8 x = q8::load_b<K>(xr, srow, c0 + j, t);
                q8::chunk_mma<T>(q8::decode<T>(ca[j], t, grid), q8::decode<T>(cb[j], t, grid), x, t, acc);
            }
        }
#pragma unroll
        for (int v = 0; v < 4; ++v) part[warp][lane][v] = acc[v];
        __syncthreads();
        if (threadIdx.x < DOWN_PAR * 32 && base + (threadIdx.x >> 5) < U) {
            const int pp = threadIdx.x >> 5;
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int jj = 0; jj < DOWN_GROUPS; ++jj)
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[pp * DOWN_GROUPS + jj][lane][v];
            float(&y)[TILE][MAXM] = ybuf[base + pp];
            y[g][2 * t] = bf16_round(s[0]);
            y[g][2 * t + 1] = bf16_round(s[1]);
            y[g + 8][2 * t] = bf16_round(s[2]);
            y[g + 8][2 * t + 1] = bf16_round(s[3]);
        }
        __syncthreads();
    }
    pdl_trigger();

    if (yout) {
        for (int i = threadIdx.x; i < TILE * M * TOPK; i += blockDim.x) {
            const int r = i % TILE, sl = i / TILE, n = sl / TOPK;
            const int uu = slot_u[sl];
            if (uu != 255) yout[size_t(sl) * H + tile * TILE + r] = ybuf[uu][r][n];
        }
        return;
    }
    if (threadIdx.x < TILE * M) {
        const int r = threadIdx.x & (TILE - 1), n = threadIdx.x / TILE;
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const int sl = n * TOPK + k;
            s = __fadd_rn(s, __fmul_rn(ld_dep(wts + sl), ybuf[slot_u[sl]][r][n]));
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
}

using UpQ8Kernel = decltype(&moe_up_q8_kernel<2>);
using DownQ8Kernel = decltype(&moe_down_q8_kernel<2>);
UpQ8Kernel up_q8_kernel(Format f) {
    switch (f) {
        case Format::IQ1_S: return moe_up_q8_kernel<int(Format::IQ1_S)>;
        case Format::IQ2_XXS: return moe_up_q8_kernel<int(Format::IQ2_XXS)>;
        case Format::IQ2_XS: return moe_up_q8_kernel<int(Format::IQ2_XS)>;
        case Format::IQ2_S: return moe_up_q8_kernel<int(Format::IQ2_S)>;
        case Format::IQ3_XXS: return moe_up_q8_kernel<int(Format::IQ3_XXS)>;
        case Format::IQ3_S: return moe_up_q8_kernel<int(Format::IQ3_S)>;
        case Format::IQ4_NL: return moe_up_q8_kernel<int(Format::IQ4_NL)>;
        case Format::Q2_0: return moe_up_q8_kernel<int(Format::Q2_0)>;
        default: break;
    }
    throw std::invalid_argument("moe: no int8 kernel for this w13 encoding");
}
DownQ8Kernel down_q8_kernel(Format f) {
    switch (f) {
        case Format::IQ1_S: return moe_down_q8_kernel<int(Format::IQ1_S)>;
        case Format::IQ2_XXS: return moe_down_q8_kernel<int(Format::IQ2_XXS)>;
        case Format::IQ2_XS: return moe_down_q8_kernel<int(Format::IQ2_XS)>;
        case Format::IQ2_S: return moe_down_q8_kernel<int(Format::IQ2_S)>;
        case Format::IQ3_XXS: return moe_down_q8_kernel<int(Format::IQ3_XXS)>;
        case Format::IQ3_S: return moe_down_q8_kernel<int(Format::IQ3_S)>;
        case Format::IQ4_NL: return moe_down_q8_kernel<int(Format::IQ4_NL)>;
        case Format::Q2_0: return moe_down_q8_kernel<int(Format::Q2_0)>;
        default: break;
    }
    throw std::invalid_argument("moe: no int8 kernel for this w2 encoding");
}
