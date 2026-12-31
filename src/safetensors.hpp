#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace q4e {

// A memory-mapped .safetensors file: its tensors' dtype, shape and bytes.
class Safetensors {
public:
  struct Entry {
    std::string dtype; // "BF16", "F32", ...
    std::vector<uint64_t> shape; // outermost first, as torch stores it
    uint64_t offset = 0; // from the file start
    uint64_t bytes = 0;
    const uint8_t *data = nullptr;
  };

  explicit Safetensors(const std::string &path);
  ~Safetensors();
  Safetensors(const Safetensors &) = delete;
  Safetensors &operator=(const Safetensors &) = delete;

  // The BF16 tensor `name`; the second form also requires its shape.
  const Entry &tensor(const std::string &name) const;
  const Entry &tensor(const std::string &name, const std::vector<uint64_t> &shape) const;
  const std::map<std::string, Entry> &tensors() const { return tensors_; }
  uint8_t *base() const { return base_; }
  uint64_t size() const { return size_; }
  const std::string &path() const { return path_; }

private:
  std::string path_;
  std::map<std::string, Entry> tensors_;
  int fd_ = -1;
  uint8_t *base_ = nullptr;
  uint64_t size_ = 0;
};

} // namespace q4e
