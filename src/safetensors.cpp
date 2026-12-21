#include "safetensors.hpp"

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
      if (*p == '\\') ++p;
      s += *p++;
    }
    ++p;
    return s;
  }
  uint64_t num() {
    ws();
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') v = v * 10 + uint64_t(*p++ - '0');
    return v;
  }
  void skip() {
    ws();
    if (peek('"')) { str(); return; }
    if (peek('{')) {
      expect('{');
      while (!peek('}')) { str(); expect(':'); skip(); if (peek(',')) expect(','); }
      expect('}');
      return;
    }
    if (peek('[')) {
      expect('[');
      while (!peek(']')) { skip(); if (peek(',')) expect(','); }
      expect(']');
      return;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']') ++p;
  }
};

} // namespace

Safetensors::Safetensors(const std::string &path) {
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) throw std::runtime_error("cannot open " + path);
  struct stat st {};
  ::fstat(fd_, &st);
  size_ = uint64_t(st.st_size);
  void *m = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
  if (m == MAP_FAILED) throw std::runtime_error("cannot mmap " + path);
  base_ = static_cast<uint8_t *>(m);
  uint64_t headerBytes;
  std::memcpy(&headerBytes, base_, 8);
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
          if (key == "shape") e.shape = v;
          else begin = v.at(0), end = v.at(1);
        } else j.skip();
        if (j.peek(',')) j.expect(',');
      }
      j.expect('}');
      e.offset = dataStart + begin;
      e.bytes = end - begin;
      if (e.offset + e.bytes > size_) throw std::runtime_error("safetensors tensor past end: " + name);
      e.data = base_ + e.offset;
      tensors_.emplace(name, std::move(e));
    }
    if (j.peek(',')) j.expect(',');
  }
}

Safetensors::~Safetensors() {
  if (base_) ::munmap(base_, size_);
  if (fd_ >= 0) ::close(fd_);
}

const Safetensors::Entry &Safetensors::tensor(const std::string &name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::runtime_error("missing draft tensor " + name);
  return it->second;
}

} // namespace q4e
