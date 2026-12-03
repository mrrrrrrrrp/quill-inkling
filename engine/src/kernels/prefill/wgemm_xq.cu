// quill GSQ-RCO: grouped expert GEMMs of the prefill over planar ggml experts (kernels/moe/xq.h).
//
// Same tiles, routing lists and epilogues as wgemm.cu (128 weight rows x up to TM pair rows per CTA, K in steps of
// 64, mma.m16n8k16 BF16 with FP32 accumulation), but the weights are decoded once per CTA into a BF16 tile in shared
// memory: each of the 256 threads decodes one 32-column chunk of one weight row per step (the decode kernels'
// xload / xdecode, so the values are the decode path's bf16(ggml value)) one step ahead, its loads for the step
// after that in flight under the MMAs. B fragments then come from the tile by ldmatrix.
#include "kernels/moe/xq.cuh"
#include "kernels/prefill/common.cuh"
#include "kernels/prefill/prefill.h"

#include <cmath>
#include <stdexcept>

namespace ingine::kernels::prefill {
namespace {

using moe::XType;
namespace xq = moe::xq;

enum class Mode { Up, Down };

constexpr int TN = 128, BK = 64;
constexpr int AS = 3;  // activation stages
constexpr int NT = 256;
constexpr int KCH = BK / 8;  // 16-byte chunks per tile row (A and B)

template <int TM>
struct XCfg {
  static constexpr int A_BYTES = TM * BK * 2;
  static constexpr int B_BYTES = TN * BK * 2;
  static constexpr int OFF_B = AS * A_BYTES;
  static constexpr int SMEM = OFF_B + 2 * B_BYTES;
  static_assert(SMEM <= 101376);
};

struct XArgs {
  const uint8_t* codes = nullptr;               // per-array pools (slot_ptr null)
  const int* slot_map = nullptr;
  const unsigned long long* slot_ptr = nullptr;
  long long off_w = 0;
  const uint16_t* a = nullptr;
  MoeWork w;
  uint16_t* out = nullptr;
};

__device__ __forceinline__ float softcap(float x, float cap) { return tanhf(x * (1.f / cap)) * cap; }

template <XType T, Mode MODE, int K, int TM>
__global__ void __launch_bounds__(NT, 1) wgemm_xq_kernel(const XArgs g) {
  constexpr int KS = K / BK;
  constexpr int NE = MODE == Mode::Up ? 2 * kInter : kHidden;
  constexpr std::size_t MB = moe::matrix_bytes(T, NE, K);
  using C = XCfg<TM>;
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

  constexpr int NTILES_N = NE / TN;
  const int tile_idx = blockIdx.x / NTILES_N;
  if (tile_idx >= *g.w.tiles_n) return;
  const int4 tile = g.w.tiles[tile_idx];
  const int e0 = tile.x, pb = tile.y, n = tile.z;
  const int e = g.slot_map ? g.slot_map[e0] : e0;
  if (e < 0) return;
  const int n0 = (blockIdx.x % NTILES_N) * TN;
  const uint8_t* mat = g.slot_ptr ? reinterpret_cast<const uint8_t*>(g.slot_ptr[e]) + g.off_w : g.codes + std::size_t(e) * MB;

  // activation rows of this thread's cp.async chunks: rows tid / 8 + 32 i, chunk tid % 8
  const uint16_t* arow[TM / 32];
#pragma unroll
  for (int i = 0; i < TM / 32; ++i) {
    const int r = (tid >> 3) + 32 * i;
    const int rr = r < n ? r : 0;
    if constexpr (MODE == Mode::Up) arow[i] = g.a + size_t(g.w.pair_token[pb + rr]) * K;
    else arow[i] = g.a + size_t(pb + rr) * K;
  }
  auto load_a = [&](int ks) {
    uint16_t* A = reinterpret_cast<uint16_t*>(smem + (ks % AS) * C::A_BYTES);
#pragma unroll
    for (int i = 0; i < TM / 32; ++i) {
      const int r = (tid >> 3) + 32 * i, c = tid & 7;
      cp_async16(A + swz<KCH>(r, c), arow[i] + ks * BK + c * 8, r < n ? 16 : 0);
    }
  };
  auto issue = [&](int j) {
    if (j < KS) load_a(j);
    cp_commit();
  };

  // weight decoding: thread -> row tid / 2 of the tile, 32-column half tid % 2 of each 64-column step
  const int wrow = tid >> 1, whalf = tid & 1;
  const std::size_t grow = std::size_t(n0 + wrow);
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  auto load_w = [&](int ks) { return xq::xload<T, NE, K>(mat, grow, ks * 2 + whalf, pol); };
  auto store_w = [&](int ks, const xq::XChunk& ch) {
    std::uint32_t o[16];
    xq::xdecode<T>(ch, o);
    uint16_t* B = reinterpret_cast<uint16_t*>(smem + C::OFF_B + (ks & 1) * C::B_BYTES);
#pragma unroll
    for (int q = 0; q < 4; ++q)
      *reinterpret_cast<uint4*>(B + swz<KCH>(wrow, whalf * 4 + q)) = make_uint4(o[4 * q], o[4 * q + 1], o[4 * q + 2], o[4 * q + 3]);
  };

  xq::XChunk wnext = load_w(0);
  store_w(0, wnext);
  if (KS > 1) wnext = load_w(1);
#pragma unroll
  for (int j = 0; j < AS - 1; ++j) issue(j);

  const int c = lane & 3;
  const int mact = min((n + 15) / 16, TM / 16);
  float acc[TM / 16][2][4];
#pragma unroll
  for (int a = 0; a < TM / 16; ++a)
#pragma unroll
    for (int b = 0; b < 2; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;

#pragma unroll 1
  for (int ks = 0; ks < KS; ++ks) {
    cp_wait<AS - 2>();
    __syncthreads();  // A(ks) landed, B(ks) decoded, everyone is done with the buffers of step ks - 1
    issue(ks + AS - 1);
    if (ks + 1 < KS) {
      store_w(ks + 1, wnext);  // into the buffer step ks - 1 used
      if (ks + 2 < KS) wnext = load_w(ks + 2);
    }
    const uint16_t* A = reinterpret_cast<const uint16_t*>(smem + (ks % AS) * C::A_BYTES);
    const uint16_t* B = reinterpret_cast<const uint16_t*>(smem + C::OFF_B + (ks & 1) * C::B_BYTES);
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      unsigned b[4];
      ldmatrix_x4(b[0], b[1], b[2], b[3],
                  smem_addr(B + swz<KCH>(warp * 16 + ((lane >> 4) << 3) + (lane & 7), kk * 2 + ((lane >> 3) & 1))));
#pragma unroll
      for (int mt = 0; mt < TM / 16; ++mt) {
        if (mt >= mact) break;
        unsigned a[4];
        ldmatrix_x4(a[0], a[1], a[2], a[3], smem_addr(A + swz<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4))));
        mma_bf16(acc[mt][0], a, b[0], b[1]);
        mma_bf16(acc[mt][1], a, b[2], b[3]);
      }
    }
  }
  cp_wait<0>();

#pragma unroll
  for (int mt = 0; mt < TM / 16; ++mt) {
    if (mt >= mact) continue;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = mt * 16 + (lane >> 2) + half * 8;
      if (row >= n) continue;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int cl = warp * 16 + nt * 8 + c * 2;  // column inside the tile
        const float c0 = acc[mt][nt][2 * half], c1 = acc[mt][nt][2 * half + 1];
        if constexpr (MODE == Mode::Up) {
          const float gt = round_bf16(c0), u = round_bf16(c1);
          const float sig = 1.f / (1.f + expf(-gt));
          const float v = __fmul_rn(__fmul_rn(softcap(gt, 4.f), sig), softcap(u, 25.f));
          g.out[size_t(pb + row) * kInter + (n0 + cl) / 2] = f2bf_bits(v);
        } else {
          const int dst = g.w.pair_dst[pb + row];
          *reinterpret_cast<uint32_t*>(g.out + size_t(dst) * kHidden + n0 + cl) = pack_bf16x2(c0, c1);
        }
      }
    }
  }
}

template <XType T, Mode MODE, int K, int TM>
void launch(const XArgs& g, int grid, cudaStream_t stream) {
  constexpr int SMEM = XCfg<TM>::SMEM;
  static const cudaError_t attr =
      cudaFuncSetAttribute(wgemm_xq_kernel<T, MODE, K, TM>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  if (attr != cudaSuccess) throw std::runtime_error("prefill wgemm_xq: shared memory attribute failed");
  wgemm_xq_kernel<T, MODE, K, TM><<<grid, NT, SMEM, stream>>>(g);
}

template <Mode MODE, int K>
void launch_type(XType t, const XArgs& g, int tm, int grid, cudaStream_t stream) {
#define QUILL_XQ_CASE(X)                                       \
  case XType::X:                                               \
    if (tm == 32) launch<XType::X, MODE, K, 32>(g, grid, stream); \
    else launch<XType::X, MODE, K, 128>(g, grid, stream);       \
    return;
  switch (t) {
    QUILL_XQ_CASE(IQ1_S)
    QUILL_XQ_CASE(IQ2_XXS)
    QUILL_XQ_CASE(IQ2_XS)
    QUILL_XQ_CASE(IQ2_S)
    QUILL_XQ_CASE(IQ3_XXS)
    QUILL_XQ_CASE(IQ3_S)
    QUILL_XQ_CASE(IQ4_NL)
    QUILL_XQ_CASE(Q2_0)
    default: break;
  }
#undef QUILL_XQ_CASE
  throw std::invalid_argument("prefill wgemm_xq: not a ggml expert type");
}

}  // namespace

void moe_gate_up_xq(const MoeExperts& e, const __nv_bfloat16* x, int T, const MoeWork& w, __nv_bfloat16* act,
                    cudaStream_t stream) {
  XArgs g;
  g.codes = static_cast<const uint8_t*>(e.w13), g.slot_map = e.slot_map, g.slot_ptr = e.slot_ptr, g.off_w = 0;
  g.a = reinterpret_cast<const uint16_t*>(x), g.w = w, g.out = reinterpret_cast<uint16_t*>(act);
  launch_type<Mode::Up, kHidden>(XType(e.fmt), g, moe_tile_rows(T), 2 * kInter / TN * moe_max_tiles(T), stream);
}

void moe_down_xq(const MoeExperts& e, const __nv_bfloat16* act, int T, const MoeWork& w, __nv_bfloat16* down,
                 cudaStream_t stream) {
  XArgs g;
  g.codes = static_cast<const uint8_t*>(e.w2), g.slot_map = e.slot_map, g.slot_ptr = e.slot_ptr, g.off_w = e.off2;
  g.a = reinterpret_cast<const uint16_t*>(act), g.w = w, g.out = reinterpret_cast<uint16_t*>(down);
  launch_type<Mode::Down, kInter>(XType(e.fmt2), g, moe_tile_rows(T), kHidden / TN * moe_max_tiles(T), stream);
}

}  // namespace ingine::kernels::prefill
