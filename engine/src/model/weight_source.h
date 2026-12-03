// quill: the model's tensors by checkpoint name ("model.llm.layers.3.attn.wq_du.weight"), from the Hugging Face
// safetensors checkpoint or from a GSQ-RCO GGUF file (llama.cpp's inkling2_loop layout). For a GGUF the names map to
// the GGUF's tensors (blk.<l>.*), quantised dense tensors are dequantised on the host and the tensors llama.cpp's
// converter transposed are put back in checkpoint layout, so the loader sees the checkpoint.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace ingine {
class GgufFile;
class SafetensorsModel;
}  // namespace ingine

namespace ingine::model {

class WeightSource {
 public:
  explicit WeightSource(const std::filesystem::path& model_dir);  // safetensors checkpoint
  explicit WeightSource(std::shared_ptr<const GgufFile> gguf);
  ~WeightSource();
  WeightSource(const WeightSource&) = delete;
  WeightSource& operator=(const WeightSource&) = delete;

  bool is_gguf() const { return gguf_ != nullptr; }
  const GgufFile* gguf() const { return gguf_.get(); }
  const SafetensorsModel* safetensors() const { return st_.get(); }

  bool contains(const std::string& name) const;
  std::int64_t numel(const std::string& name) const;
  // values in checkpoint layout (any stored type)
  std::vector<float> f32(const std::string& name) const;
  // rows [0, rows) of a [*, cols] matrix as BF16 bits: the stored BF16, or the dequantised values rounded to nearest
  // even (GGUF)
  std::vector<std::uint16_t> bf16_rows(const std::string& name, std::int64_t rows, std::int64_t cols) const;

 private:
  std::unique_ptr<SafetensorsModel> st_;
  std::shared_ptr<const GgufFile> gguf_;
};

// GGUF name of a checkpoint tensor; transform: 0 none, 1 transpose (rel_logits_proj), 2 static conv (flip + transpose).
// Empty when the name has no GGUF counterpart.
std::string gguf_name(const std::string& checkpoint_name, int* transform = nullptr);

}  // namespace ingine::model
