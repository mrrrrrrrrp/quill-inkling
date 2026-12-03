// quill: GGUF reader (gguf.h).
#include "core/gguf.h"

#include <cstring>
#include <stdexcept>

namespace ingine {
namespace {

// Buffered sequential reader over the header.
class Cursor {
 public:
  Cursor(platform::FileHandle fd, std::uint64_t size, const std::string& what) : fd_(fd), size_(size), what_(what) {}

  void raw(void* dst, std::size_t n) {
    auto* d = static_cast<char*>(dst);
    while (n) {
      if (pos_ == len_) fill();
      const std::size_t k = std::min(n, len_ - pos_);
      std::memcpy(d, buf_.data() + pos_, k);
      d += k, n -= k, pos_ += k;
    }
  }
  template <class T>
  T get() {
    T v;
    raw(&v, sizeof(T));
    return v;
  }
  std::string str() {
    const auto n = get<std::uint64_t>();
    if (n > (std::uint64_t(1) << 30)) throw std::runtime_error(what_ + ": implausible string length");
    std::string s(std::size_t(n), '\0');
    raw(s.data(), s.size());
    return s;
  }
  void skip(std::uint64_t n) {
    while (n) {
      if (pos_ == len_) fill();
      const std::uint64_t k = std::min<std::uint64_t>(n, len_ - pos_);
      pos_ += std::size_t(k), n -= k;
    }
  }
  std::uint64_t offset() const { return file_pos_ - (len_ - pos_); }

 private:
  void fill() {
    if (file_pos_ >= size_) throw std::runtime_error(what_ + ": truncated header");
    const std::size_t want = std::size_t(std::min<std::uint64_t>(buf_.size(), size_ - file_pos_));
    const std::int64_t got = platform::read_at(fd_, buf_.data(), want, file_pos_);
    if (got <= 0) throw std::runtime_error(what_ + ": read failed: " + platform::last_error());
    file_pos_ += std::uint64_t(got), len_ = std::size_t(got), pos_ = 0;
  }
  platform::FileHandle fd_;
  std::uint64_t size_, file_pos_ = 0;
  std::string what_;
  std::vector<char> buf_ = std::vector<char>(std::size_t(1) << 20);
  std::size_t len_ = 0, pos_ = 0;
};

enum : std::uint32_t {
  T_U8 = 0, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64,
};

double number_of(Cursor& c, std::uint32_t t) {
  switch (t) {
    case T_U8: return c.get<std::uint8_t>();
    case T_I8: return c.get<std::int8_t>();
    case T_U16: return c.get<std::uint16_t>();
    case T_I16: return c.get<std::int16_t>();
    case T_U32: return c.get<std::uint32_t>();
    case T_I32: return c.get<std::int32_t>();
    case T_F32: return c.get<float>();
    case T_BOOL: return c.get<std::uint8_t>() ? 1.0 : 0.0;
    case T_U64: return double(c.get<std::uint64_t>());
    case T_I64: return double(c.get<std::int64_t>());
    case T_F64: return c.get<double>();
  }
  throw std::runtime_error("gguf: unknown value type " + std::to_string(t));
}

}  // namespace

std::int64_t GgufTensor::numel() const {
  std::int64_t n = 1;
  for (std::int64_t d : ne) n *= d;
  return n;
}

GgufFile::GgufFile(const std::filesystem::path& path) : path_(path) {
  const std::string what = "gguf " + path.string();
  fd_ = platform::open_read(path);
  if (fd_ == platform::kInvalidFile) throw std::runtime_error(what + ": cannot open: " + platform::last_error());
  try {
    const std::uint64_t size = platform::file_size(fd_);
    Cursor c(fd_, size, what);
    char magic[4];
    c.raw(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error(what + ": not a GGUF file");
    version_ = c.get<std::uint32_t>();
    if (version_ < 2 || version_ > 3) throw std::runtime_error(what + ": unsupported version " + std::to_string(version_));
    const auto n_tensors = c.get<std::uint64_t>();
    const auto n_kv = c.get<std::uint64_t>();
    for (std::uint64_t i = 0; i < n_kv; ++i) {
      std::string key = c.str();
      const auto t = c.get<std::uint32_t>();
      if (t == T_STR) {
        strings_[key] = c.str();
      } else if (t == T_ARR) {
        const auto at = c.get<std::uint32_t>();
        const auto n = c.get<std::uint64_t>();
        if (at == T_STR) {
          for (std::uint64_t k = 0; k < n; ++k) c.skip(c.get<std::uint64_t>());
        } else if (at == T_ARR) {
          throw std::runtime_error(what + ": nested arrays are not supported (" + key + ")");
        } else {
          std::vector<double> v(static_cast<std::size_t>(n));
          for (auto& x : v) x = number_of(c, at);
          arrays_[key] = std::move(v);
        }
      } else {
        numbers_[key] = number_of(c, t);
      }
    }
    tensors_.reserve(std::size_t(n_tensors));
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
      GgufTensor g;
      g.name = c.str();
      const auto nd = c.get<std::uint32_t>();
      if (nd == 0 || nd > 4) throw std::runtime_error(what + ": " + g.name + ": bad rank");
      for (std::uint32_t d = 0; d < nd; ++d) g.ne.push_back(std::int64_t(c.get<std::uint64_t>()));
      const auto ty = c.get<std::uint32_t>();
      if (!ggml::known(ty)) throw std::runtime_error(what + ": " + g.name + ": unsupported ggml type " + std::to_string(ty));
      g.type = ggml::Type(ty);
      g.offset = c.get<std::uint64_t>();
      if (g.ne[0] % ggml::block_elems(g.type)) throw std::runtime_error(what + ": " + g.name + ": row not whole blocks");
      g.bytes = ggml::row_bytes(g.type, g.ne[0]) * std::uint64_t(g.rows());
      index_[g.name] = tensors_.size();
      tensors_.push_back(std::move(g));
    }
    const std::uint64_t align = std::uint64_t(number_or("general.alignment", 32));
    const std::uint64_t data = (c.offset() + align - 1) / align * align;
    for (GgufTensor& g : tensors_) {
      g.offset += data;
      if (g.offset + g.bytes > size) throw std::runtime_error(what + ": " + g.name + " lies past the end of the file");
    }
  } catch (...) {
    platform::close_file(fd_);
    throw;
  }
}

GgufFile::~GgufFile() {
  if (fd_ != platform::kInvalidFile) platform::close_file(fd_);
}

std::optional<double> GgufFile::number(std::string_view key) const {
  const auto it = numbers_.find(key);
  if (it == numbers_.end()) return std::nullopt;
  return it->second;
}
std::optional<std::string> GgufFile::string(std::string_view key) const {
  const auto it = strings_.find(key);
  if (it == strings_.end()) return std::nullopt;
  return it->second;
}
const std::vector<double>* GgufFile::numbers(std::string_view key) const {
  const auto it = arrays_.find(key);
  return it == arrays_.end() ? nullptr : &it->second;
}

const GgufTensor* GgufFile::find(std::string_view name) const {
  const auto it = index_.find(std::string(name));
  return it == index_.end() ? nullptr : &tensors_[it->second];
}
const GgufTensor& GgufFile::at(std::string_view name) const {
  const GgufTensor* t = find(name);
  if (!t) throw std::runtime_error("gguf: no tensor " + std::string(name) + " in " + path_.string());
  return *t;
}

void GgufFile::read_range(std::uint64_t offset, std::uint64_t bytes, void* dst) const {
  auto* d = static_cast<char*>(dst);
  while (bytes) {
    const std::size_t want = std::size_t(std::min<std::uint64_t>(bytes, std::uint64_t(1) << 30));
    const std::int64_t got = platform::read_at(fd_, d, want, offset);
    if (got <= 0) throw std::runtime_error("gguf: read failed in " + path_.string() + ": " + platform::last_error());
    d += got, offset += std::uint64_t(got), bytes -= std::uint64_t(got);
  }
}

std::vector<std::uint8_t> GgufFile::read(const GgufTensor& t) const {
  std::vector<std::uint8_t> v(std::size_t(t.bytes));
  read(t, v.data());
  return v;
}

std::vector<float> GgufFile::read_f32(const GgufTensor& t) const {
  const std::vector<std::uint8_t> raw = read(t);
  std::vector<float> out(std::size_t(t.numel()));
  const std::size_t rb = ggml::row_bytes(t.type, t.ne[0]);
  for (std::int64_t r = 0; r < t.rows(); ++r)
    ggml::dequant_row(t.type, raw.data() + std::size_t(r) * rb, out.data() + std::size_t(r) * std::size_t(t.ne[0]), t.ne[0]);
  return out;
}

}  // namespace ingine
