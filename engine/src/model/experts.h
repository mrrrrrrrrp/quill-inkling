// quill: hybrid routed-expert storage for a GPU that cannot hold every expert.
//
// Every expert of every layer lives in pinned host memory in its encoding: the checkpoint's NVFP4 (codes + E4M3
// block scales + an FP32 factor) or MXFP8 (E4M3 codes + E8M0 block scales), or a GGUF file's ggml i-quants repacked
// into planes (kernels/moe/xq.h). The GPU holds expert *slots*: records [w13 | w13 scales | w2 | w2 scales] in one
// device region (a slot directory: slot s at slot_addr(s), slot_ptr() on the device for the kernels). A slot is
// sized for one format (a layer's experts may differ in size from another layer's); the last `staging` slots are
// sized for the largest format and take any expert (the prefill streams non-resident experts into them).
// slot_map (device int32 [24][128]) maps (layer, expert) -> slot or -1. Decode: resident experts run on the GPU, the
// others on the CPU tier (cpu_tier.h).
//
// Slot ids follow addresses (slot 0 lowest). In a shared region the full-attention KV cache grows upwards from the
// region's start and takes the slots below its front (evict_below); slots are placed from the top down in priority
// order, so the KV front reaches the least wanted experts first.
#pragma once

#include "core/arena.h"
#include "core/host_memory.h"
#include "model/model_data.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace ingine {
class GgufFile;
}

namespace ingine::model {

struct ExpertBytes {  // bytes of one expert's four arrays (ggml formats: no scale arrays)
  std::size_t w13 = 0, w13s = 0, w2 = 0, w2s = 0;
  std::size_t total() const { return w13 + w13s + w2 + w2s; }
  // record offsets: w13 at 0
  std::size_t off13s() const { return w13; }
  std::size_t off2() const { return w13 + w13s; }
  std::size_t off2s() const { return w13 + w13s + w2; }
};
ExpertBytes expert_bytes(ExpertFormat fmt);

struct HostLayerExperts {
  ExpertFormat fmt = ExpertFormat::NVFP4;
  std::byte* w13 = nullptr;   // [128] experts, each ExpertBytes::w13
  std::byte* w13s = nullptr;
  std::byte* w2 = nullptr;
  std::byte* w2s = nullptr;
  std::array<float, EXPERTS> f13{}, f2{};  // NVFP4 factors (1 otherwise)
  const std::byte* expert_w13(int e) const;
  const std::byte* expert_w13s(int e) const;
  const std::byte* expert_w2(int e) const;
  const std::byte* expert_w2s(int e) const;
};

class ExpertStore {
 public:
  ExpertStore() = default;
  ExpertStore(const ExpertStore&) = delete;
  ExpertStore& operator=(const ExpertStore&) = delete;
  ~ExpertStore();

  // Reads every layer's experts from the checkpoint into pinned host memory.
  // mxfp8_as_nvfp4: MXFP8 layers (20-23) are re-encoded as NVFP4 (half the bytes; lossy) and formats() says so.
  void load_host(const std::filesystem::path& model_dir, const std::array<ExpertFormat, LAYERS>& formats,
                 bool mxfp8_as_nvfp4 = false);
  // quill GSQ-RCO: every layer's blk.<l>.ffn_gate_up_exps / ffn_down_exps of a GGUF file, repacked into planes
  // (w13 rows interleaved). formats: the layers' ggml pairs.
  void load_host_gguf(const GgufFile& gguf, const std::array<ExpertFormat, LAYERS>& formats);

  struct Pair {
    int layer, expert;
  };
  // Own device region of `budget_bytes`: resident slots by priority plus `staging` staging slots.
  void build_pools(std::size_t budget_bytes, int staging, std::vector<Pair> priority, cudaStream_t stream);
  // Slots in [region, region + bytes) from the top down; [region, region + kv_max) may be claimed by the KV cache
  // (ensure below). Throws when kv_max plus the staging slots do not fit.
  void build_pools_shared(char* region, std::size_t bytes, std::size_t kv_max, int staging,
                          std::vector<Pair> priority, cudaStream_t stream);
  bool shared() const { return shared_; }
  // Slots below the KV front (region + front_bytes) are unmapped (stream-ordered); returns how many.
  int evict_below(std::size_t front_bytes, cudaStream_t stream);
  // First slot whose record starts at or above the KV front (shared region; 0 otherwise).
  int first_usable(std::size_t front_bytes) const;

  // ---- slot directory
  int slots() const { return int(slot_off_.size()); }
  int staging() const { return staging_; }
  int resident_slots() const { return slots() - staging_; }  // the staging slots are [resident_slots(), slots())
  char* slot_addr(int s) const { return region_base_ + slot_off_[std::size_t(s)]; }
  std::size_t slot_offset(int s) const { return slot_off_[std::size_t(s)]; }  // from region()
  std::size_t slot_size(int s) const { return slot_size_[std::size_t(s)]; }
  // the slot can hold an expert of layer l (its format's record, or a staging slot)
  bool slot_takes(int s, int l) const { return slot_key_[std::size_t(s)] < 0 || slot_key_[std::size_t(s)] == formats_[l].key(); }
  int slot_key(int s) const { return slot_key_[std::size_t(s)]; }  // ExpertFormat::key(), -1 = any (staging)
  const unsigned long long* slot_ptr() const { return static_cast<const unsigned long long*>(slot_ptr_.p); }
  float* f13() const { return static_cast<float*>(f13_.p); }  // device [slots]: NVFP4 factors of the occupants
  float* f2() const { return static_cast<float*>(f2_.p); }
  char* region() const { return region_base_; }
  std::size_t region_bytes() const { return region_bytes_; }

  const HostLayerExperts& host(int l) const { return host_[l]; }
  // quill: device-visible alias of a pointer into the host expert region (registered, mapped), else nullptr
  const unsigned char* host_device(const void* p) const {
    if (!region_.device_ptr()) return nullptr;
    return static_cast<const unsigned char*>(region_.device_ptr()) + (static_cast<const std::byte*>(p) - region_.data());
  }
  const float* pinned_factors_device(int l);  // pinned [128][2] factors of layer l (device-visible)
  const std::int32_t* slot_map(int l) const { return static_cast<const std::int32_t*>(slot_map_.p) + l * EXPERTS; }
  std::int32_t host_slot(int l, int e) const { return host_map_[l][e]; }
  int resident_count(int l) const;
  int resident_total() const;

  // Copies (layer, expert) from host memory into `slot` (stream-ordered H2D).
  // factors = false: the slot's f13 / f2 are set elsewhere (prefill staging: set_stage_factors)
  void upload(int l, int e, int slot, cudaStream_t stream, bool factors = true) const;
  // Default priority order: loop layers (three visits per token) first, then the rest by layer.
  static std::vector<Pair> default_priority(const std::array<ExpertFormat, LAYERS>& formats);

  // quill adaptive residency: (layer, expert) -> slot (or -1) in the host map and, stream-ordered, the device map
  // (4-byte copies from a pinned ring). slot_owner(slot) = layer * 128 + expert or -1.
  void set_slot(int l, int e, int slot, cudaStream_t stream);
  int slot_owner(int slot) const { return owners_[std::size_t(slot)]; }

  std::size_t host_bytes() const { return host_bytes_; }
  std::size_t device_bytes() const;
  const std::array<ExpertFormat, LAYERS>& formats() const { return formats_; }

 private:
  void layout(char* region, std::size_t bytes, std::size_t kv_max, int staging, std::vector<Pair> priority,
              cudaStream_t stream);
  const float* pinned_factors(int l, int e);

  HostRegion region_;
  std::size_t host_bytes_ = 0;
  std::array<ExpertFormat, LAYERS> formats_{};
  std::array<HostLayerExperts, LAYERS> host_{};
  // slot directory
  DeviceBuffer own_region_;  // build_pools
  char* region_base_ = nullptr;
  std::size_t region_bytes_ = 0;
  bool shared_ = false;
  int staging_ = 0;
  std::vector<std::size_t> slot_off_, slot_size_;
  std::vector<int> slot_key_;
  std::vector<int> owners_;
  DeviceBuffer slot_ptr_, f13_, f2_;
  DeviceBuffer slot_map_;
  std::array<std::array<std::int32_t, EXPERTS>, LAYERS> host_map_{};
  std::int32_t* ring_ = nullptr;  // pinned [4096] sources of the device map updates
  float* fac_ = nullptr;          // pinned [LAYERS][EXPERTS][2] (f13, f2): async-safe upload sources
  int ring_pos_ = 0;
};

}  // namespace ingine::model
