// Serves a fuzz input to the parsers, which only read a file by path.
//
// The Makefile force-includes this header into every source of a fuzz target. Its macros replace the
// five system calls the parsers make, which has two advantages over a temporary file:
//  - The mapping is a heap block of exactly the input's size, so AddressSanitizer reports a read one
//    byte past the end. A real mapping is zero-filled to the end of its page and hides that.
//  - The mapping is freed after each input. A parser that throws in its constructor never unmaps or
//    closes, so real files would use up the file descriptors within seconds.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <locale>
#include <memory>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace fuzz {

// The file that every path opens while this object is alive.
class MemoryFile {
public:
  MemoryFile(const uint8_t *data, size_t size) : data_(data), size_(size) { current = this; }
  ~MemoryFile() {
    // Without an open the parser no longer reads through this header, and the target tests nothing.
    if (!opened_) std::abort();
    current = nullptr;
  }
  MemoryFile(const MemoryFile &) = delete;
  MemoryFile &operator=(const MemoryFile &) = delete;

  int open() {
    opened_ = true;
    return 0;
  }
  int fstat(struct stat *st) const {
    st->st_mode = S_IFREG | 0644;
    st->st_size = off_t(size_);
    return 0;
  }
  ssize_t read(void *buf, size_t n) {
    if (readOff_ >= size_) return 0;
    const size_t take = std::min(n, size_ - readOff_);
    std::memcpy(buf, data_ + readOff_, take);
    readOff_ += take;
    return ssize_t(take);
  }
  void *mmap(size_t size) {
    if (size == 0) return MAP_FAILED; // as the real mmap does for an empty file
    mappings_.push_back(std::make_unique<uint8_t[]>(size));
    std::memcpy(mappings_.back().get(), data_, size);
    return mappings_.back().get();
  }

  static inline MemoryFile *current = nullptr;

private:
  const uint8_t *data_;
  size_t size_;
  size_t readOff_ = 0;
  bool opened_ = false;
  std::vector<std::unique_ptr<uint8_t[]>> mappings_;
};

// Stands in for munmap and close: ~MemoryFile frees every mapping.
template <typename... Args> void ignore(Args...) {}

// Fails the run when a parser hands out a range that is not inside its file.
inline void checkInside(const uint8_t *base, uint64_t size, const uint8_t *data, uint64_t bytes) {
  const uint64_t offset = uint64_t(reinterpret_cast<uintptr_t>(data) - reinterpret_cast<uintptr_t>(base));
  if (offset > size || bytes > size - offset) std::abort();
}

// Bytes in a tensor of these dims, or UINT64_MAX when that does not fit. A parser that lets the
// product wrap accepts dims far larger than the bytes it checked.
inline uint64_t tensorBytes(uint64_t elementBytes, const std::vector<uint64_t> &dims) {
  unsigned __int128 bytes = elementBytes;
  for (uint64_t d : dims) bytes = std::min<unsigned __int128>(bytes * d, UINT64_MAX);
  return uint64_t(bytes);
}

} // namespace fuzz

#define open(...) fuzz::MemoryFile::current->open()
#define fstat(fd, st) fuzz::MemoryFile::current->fstat(st)
#define read(fd, buf, n) fuzz::MemoryFile::current->read(buf, n)
#define mmap(address, size, ...) fuzz::MemoryFile::current->mmap(size)
#define munmap(...) fuzz::ignore(__VA_ARGS__)
#define close(...) fuzz::ignore(__VA_ARGS__)
