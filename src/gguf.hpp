#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace q4e {

enum class GgmlType : uint32_t {
  F32 = 0,
  F16 = 1,
  Q8_0 = 8,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  IQ2_XS = 17,
  IQ3_XXS = 18,
  IQ4_NL = 20,
  IQ3_S = 21,
  IQ2_S = 22,
  IQ4_XS = 23,
  BF16 = 30,
};

// Elements per block and bytes per block of a ggml type.
struct BlockShape {
  uint32_t elements;
  uint32_t bytes;
};
BlockShape blockShape(GgmlType type);
const char *typeName(GgmlType type);

struct Tensor {
  std::string name;
  std::vector<uint64_t> dims; // ggml order: dims[0] is contiguous
  GgmlType type;
  uint32_t file;              // index into GgufModel::files
  uint64_t offset;            // byte offset within the file
  uint64_t bytes;
  const uint8_t *data;        // into the mmap

  uint64_t elements() const;
  uint64_t rowBytes() const;  // bytes of one dims[0] row
};

using MetaValue = std::variant<uint64_t, int64_t, double, bool, std::string, std::vector<uint64_t>,
                               std::vector<int64_t>, std::vector<double>, std::vector<std::string>>;

struct MappedFile {
  std::string path;
  int fd = -1;
  uint8_t *base = nullptr;
  uint64_t size = 0;
};

class GgufModel {
public:
  // Opens the first split; the others are found from split.count and the -0000N-of- naming.
  explicit GgufModel(const std::string &firstSplit);
  ~GgufModel();
  GgufModel(const GgufModel &) = delete;
  GgufModel &operator=(const GgufModel &) = delete;

  // The tensor `name`; the second form also requires its shape.
  const Tensor &tensor(const std::string &name) const;
  const Tensor &tensor(const std::string &name, const std::vector<uint64_t> &dims) const;
  const Tensor *find(const std::string &name) const;
  const MetaValue &meta(const std::string &key) const;
  bool hasMeta(const std::string &key) const { return metadata.count(key) != 0; }
  uint64_t metaU(const std::string &key) const;
  double metaF(const std::string &key) const;
  const std::vector<std::string> &metaStrings(const std::string &key) const;
  std::vector<uint64_t> metaUs(const std::string &key) const;

  std::vector<MappedFile> files;
  std::map<std::string, MetaValue> metadata;
  std::map<std::string, Tensor> tensors;

private:
  void parse(uint32_t fileIndex);
};

} // namespace q4e
