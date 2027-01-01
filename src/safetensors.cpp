#include "safetensors.hpp"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q4e {
namespace {

// Just enough JSON for a safetensors header: objects, arrays, strings and integers.
struct Json {
  const char *p, *end;
  void ws() {
    while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
  }
  void expect(char c) {
    ws();
    if (p >= end || *p != c) throw std::runtime_error(std::string("safetensors header: expected ") + c);
    ++p;
  }
  bool peek(char c) {
    ws();
    return p < end && *p == c;
  }
  std::string str() {
    expect('"');
    std::string s;
    while (p < end && *p != '"') {
      if (*p == '\\') {
        ++p;
        if (p == end) break;
      }
      s += *p++;
    }
    expect('"');
    return s;
  }
  uint64_t num() {
    ws();
    uint64_t v = 0;
    const auto [next, error] = std::from_chars(p, end, v);
    if (error != std::errc{}) throw std::runtime_error("safetensors header: expected a number");
    p = next;
    return v;
  }
  void skip(int depth = 0) {
    if (depth > 64) throw std::runtime_error("safetensors header: nested too deeply");
    ws();
    if (peek('"')) { str(); return; }
    if (peek('{')) {
      expect('{');
      while (!peek('}')) { str(); expect(':'); skip(depth + 1); if (peek(',')) expect(','); }
      expect('}');
      return;
    }
    if (peek('[')) {
      expect('[');
      while (!peek(']')) { skip(depth + 1); if (peek(',')) expect(','); }
      expect(']');
      return;
    }
    const char *start = p;
    while (p < end && *p != ',' && *p != '}' && *p != ']') ++p;
    if (p == start) throw std::runtime_error("safetensors header: expected a value");
  }
};

bool isBf16Size(const std::vector<uint64_t> &shape, uint64_t bytes) {
  uint64_t want = 2;
  for (uint64_t d : shape)
    if (__builtin_mul_overflow(want, d, &want)) return false;
  return want == bytes;
}

} // namespace

Safetensors::Safetensors(const std::string &path) : path_(path) {
  fd_ = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
  if (fd_ < 0) throw std::runtime_error("cannot open " + path);
  try {
    struct stat st {};
    if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0)
      throw std::runtime_error("not a non-empty regular file: " + path);
    size_ = uint64_t(st.st_size);
    void *m = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (m == MAP_FAILED) throw std::runtime_error("cannot mmap " + path);
    base_ = static_cast<uint8_t *>(m);
    uint64_t headerBytes = 0;
    if (size_ >= 8) std::memcpy(&headerBytes, base_, 8);
    if (size_ < 8 || headerBytes > size_ - 8) throw std::runtime_error("safetensors header past end: " + path);
    const uint64_t dataStart = 8 + headerBytes;
    Json j{reinterpret_cast<const char *>(base_ + 8), reinterpret_cast<const char *>(base_ + dataStart)};
    j.expect('{');
    while (!j.peek('}')) {
      const std::string name = j.str();
      j.expect(':');
      if (name == "__metadata__") {
        j.skip();
      } else {
        Entry e;
        uint64_t begin = 0, end = 0;
        bool hasOffsets = false;
        j.expect('{');
        while (!j.peek('}')) {
          const std::string key = j.str();
          j.expect(':');
          if (key == "dtype") e.dtype = j.str();
          else if (key == "shape" || key == "data_offsets") {
            std::vector<uint64_t> v;
            j.expect('[');
            while (!j.peek(']')) { v.push_back(j.num()); if (j.peek(',')) j.expect(','); }
            j.expect(']');
            if (key == "shape") {
              e.shape = v;
            } else {
              if (v.size() != 2) throw std::runtime_error("safetensors tensor needs two data_offsets: " + name);
              begin = v[0], end = v[1], hasOffsets = true;
            }
          } else j.skip();
          if (j.peek(',')) j.expect(',');
        }
        j.expect('}');
        if (!hasOffsets) throw std::runtime_error("safetensors tensor missing data_offsets: " + name);
        for (uint64_t d : e.shape)
          if (d == 0) throw std::runtime_error("safetensors tensor has zero dimension: " + name);
        e.offset = dataStart + begin;
        e.bytes = end - begin;
        if (begin > end || end > size_ - dataStart) throw std::runtime_error("safetensors tensor past end: " + name);
        if (e.dtype == "BF16" && !isBf16Size(e.shape, e.bytes))
          throw std::runtime_error("safetensors tensor does not match its shape: " + name);
        e.data = base_ + e.offset;
        if (!tensors_.emplace(name, std::move(e)).second)
          throw std::runtime_error("duplicate safetensors tensor: " + name);
      }
      if (j.peek(',')) j.expect(',');
    }
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(tensors_.size());
    for (const auto &[name, entry] : tensors_)
      if (entry.bytes > 0) ranges.emplace_back(entry.offset, entry.offset + entry.bytes);
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
      if (ranges[i].first < ranges[i - 1].second)
        throw std::runtime_error("overlapping safetensors tensor data ranges: " + path);
  } catch (...) {
    if (base_) ::munmap(base_, size_);
    if (fd_ >= 0) ::close(fd_);
    throw;
  }
}

Safetensors::~Safetensors() {
  if (base_) ::munmap(base_, size_);
  if (fd_ >= 0) ::close(fd_);
}

const Safetensors::Entry &Safetensors::tensor(const std::string &name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end() || it->second.dtype != "BF16") throw std::runtime_error("no BF16 draft tensor " + name);
  return it->second;
}

const Safetensors::Entry &Safetensors::tensor(const std::string &name, const std::vector<uint64_t> &shape) const {
  const Entry &e = tensor(name);
  if (e.shape != shape)
    throw std::runtime_error("unexpected shape of draft tensor " + name +
                             " (check that the matching config.json sits next to " + path_ + ")");
  return e;
}

} // namespace q4e
