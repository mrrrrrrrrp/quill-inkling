// quill: GGUF reader (llama.cpp's model file format, version 2 and 3): metadata, tensor table, positional reads.
//
// Layout: "GGUF", u32 version, u64 tensor count, u64 key/value count, the key/values, the tensor infos
// (name, dims innermost first, ggml type, offset relative to the data section), then the data section at the next
// multiple of general.alignment (default 32).
#pragma once

#include "core/ggml_quants.h"
#include "core/platform.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ingine {

struct GgufTensor {
  std::string name;
  ggml::Type type = ggml::Type::F32;
  std::vector<std::int64_t> ne;  // dims, innermost first (ggml order: ne[0] is the row length)
  std::uint64_t offset = 0;      // absolute byte offset in the file
  std::uint64_t bytes = 0;
  std::int64_t numel() const;
  std::int64_t rows() const { return ne.empty() ? 0 : numel() / ne[0]; }  // ne[0]-element rows
};

class GgufFile {
 public:
  explicit GgufFile(const std::filesystem::path& path);  // throws std::runtime_error
  ~GgufFile();
  GgufFile(const GgufFile&) = delete;
  GgufFile& operator=(const GgufFile&) = delete;

  const std::filesystem::path& path() const { return path_; }
  std::uint32_t version() const { return version_; }

  // metadata: numbers (any integer / float / bool type) and strings; arrays of numbers. String arrays (the
  // vocabulary) are skipped.
  std::optional<double> number(std::string_view key) const;
  std::optional<std::string> string(std::string_view key) const;
  const std::vector<double>* numbers(std::string_view key) const;
  double number_or(std::string_view key, double fallback) const { return number(key).value_or(fallback); }

  const std::vector<GgufTensor>& tensors() const { return tensors_; }
  const GgufTensor* find(std::string_view name) const;
  const GgufTensor& at(std::string_view name) const;  // throws when absent

  void read_range(std::uint64_t offset, std::uint64_t bytes, void* dst) const;
  void read(const GgufTensor& t, void* dst) const { read_range(t.offset, t.bytes, dst); }
  std::vector<std::uint8_t> read(const GgufTensor& t) const;
  // the tensor's values as FP32 (any supported type)
  std::vector<float> read_f32(const GgufTensor& t) const;

 private:
  std::filesystem::path path_;
  platform::FileHandle fd_ = platform::kInvalidFile;
  std::uint32_t version_ = 0;
  std::map<std::string, double, std::less<>> numbers_;
  std::map<std::string, std::string, std::less<>> strings_;
  std::map<std::string, std::vector<double>, std::less<>> arrays_;
  std::vector<GgufTensor> tensors_;
  std::unordered_map<std::string, std::size_t> index_;
};

}  // namespace ingine
