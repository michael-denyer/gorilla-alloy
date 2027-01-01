#include "safetensors.hpp"

#include "json.hpp"

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q4e {
namespace {

bool isBf16Size(const std::vector<uint64_t> &shape, uint64_t bytes) {
  uint64_t want = 2;
  for (uint64_t d : shape)
    if (__builtin_mul_overflow(want, d, &want)) return false;
  return want == bytes;
}

uint64_t jsonUint64(const JsonValue &v, const std::string &ctx) {
  if (!v.isNumber() || !v.isInt || v.i64 < 0)
    throw std::runtime_error("safetensors header: expected non-negative integer for " + ctx);
  return uint64_t(v.i64);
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
    const std::string headerStr(reinterpret_cast<const char *>(base_ + 8), size_t(headerBytes));
    const JsonValue root = parseJson(headerStr, true);
    if (!root.isObject()) throw std::runtime_error("safetensors header must be an object: " + path);
    for (const auto &[name, val] : root.obj) {
      if (name == "__metadata__") continue;
      if (!val.isObject()) throw std::runtime_error("safetensors entry must be an object: " + name);
      Entry e;
      if (const JsonValue *dt = val.get("dtype"); dt && dt->isString()) e.dtype = dt->str;
      if (const JsonValue *sh = val.get("shape")) {
        if (!sh->isArray()) throw std::runtime_error("safetensors shape must be an array: " + name);
        for (const JsonValue &d : sh->arr) e.shape.push_back(jsonUint64(d, name + ".shape"));
      }
      const JsonValue *offs = val.get("data_offsets");
      if (!offs || !offs->isArray() || offs->arr.size() != 2)
        throw std::runtime_error("safetensors tensor needs two data_offsets: " + name);
      const uint64_t begin = jsonUint64(offs->arr[0], name + ".data_offsets");
      const uint64_t end = jsonUint64(offs->arr[1], name + ".data_offsets");
      for (uint64_t d : e.shape)
        if (d == 0) throw std::runtime_error("safetensors tensor has zero dimension: " + name);
      if (begin > end || end > size_ - dataStart) throw std::runtime_error("safetensors tensor past end: " + name);
      e.offset = dataStart + begin;
      e.bytes = end - begin;
      if (e.dtype == "BF16" && !isBf16Size(e.shape, e.bytes))
        throw std::runtime_error("safetensors tensor does not match its shape: " + name);
      e.data = base_ + e.offset;
      if (!tensors_.emplace(name, std::move(e)).second)
        throw std::runtime_error("duplicate safetensors tensor: " + name);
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
