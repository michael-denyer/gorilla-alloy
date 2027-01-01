#include "gguf.hpp"

#include <bit>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q4e {

BlockShape blockShape(GgmlType type) {
  switch (type) {
  case GgmlType::F32: return {1, 4};
  case GgmlType::F16: return {1, 2};
  case GgmlType::BF16: return {1, 2};
  case GgmlType::Q8_0: return {32, 34};
  case GgmlType::Q4_K: return {256, 144};
  case GgmlType::Q5_K: return {256, 176};
  case GgmlType::Q6_K: return {256, 210};
  case GgmlType::IQ2_XS: return {256, 74};
  case GgmlType::IQ3_XXS: return {256, 98};
  case GgmlType::IQ4_NL: return {32, 18};
  case GgmlType::IQ3_S: return {256, 110};
  case GgmlType::IQ2_S: return {256, 82};
  case GgmlType::IQ4_XS: return {256, 136};
  }
  throw std::runtime_error("unsupported ggml type " + std::to_string(uint32_t(type)));
}

const char *typeName(GgmlType type) {
  switch (type) {
  case GgmlType::F32: return "F32";
  case GgmlType::F16: return "F16";
  case GgmlType::BF16: return "BF16";
  case GgmlType::Q8_0: return "Q8_0";
  case GgmlType::Q4_K: return "Q4_K";
  case GgmlType::Q5_K: return "Q5_K";
  case GgmlType::Q6_K: return "Q6_K";
  case GgmlType::IQ2_XS: return "IQ2_XS";
  case GgmlType::IQ3_XXS: return "IQ3_XXS";
  case GgmlType::IQ4_NL: return "IQ4_NL";
  case GgmlType::IQ3_S: return "IQ3_S";
  case GgmlType::IQ2_S: return "IQ2_S";
  case GgmlType::IQ4_XS: return "IQ4_XS";
  }
  return "?";
}

uint64_t Tensor::elements() const {
  uint64_t n = 1;
  for (uint64_t d : dims)
    if (__builtin_mul_overflow(n, d, &n)) throw std::runtime_error("gguf: tensor element count overflow: " + name);
  return n;
}

uint64_t Tensor::rowBytes() const {
  const BlockShape s = blockShape(type);
  return dims[0] / s.elements * s.bytes;
}

namespace {

struct Reader {
  const uint8_t *p;
  const uint8_t *end;
  uint64_t left() const { return uint64_t(end - p); }
  template <typename T> T get() {
    if (sizeof(T) > left()) throw std::runtime_error("gguf: truncated header");
    T v;
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
  }
  std::string str() {
    const uint64_t n = get<uint64_t>();
    if (n > left()) throw std::runtime_error("gguf: truncated string");
    std::string s(reinterpret_cast<const char *>(p), n);
    p += n;
    return s;
  }
};

enum : uint32_t {
  kU8, kI8, kU16, kI16, kU32, kI32, kF32, kBool, kString, kArray, kU64, kI64, kF64
};

bool isUnsigned(uint32_t t) { return t == kU8 || t == kU16 || t == kU32 || t == kU64; }
bool isSigned(uint32_t t) { return t == kI8 || t == kI16 || t == kI32 || t == kI64; }

uint64_t readUnsigned(Reader &r, uint32_t t) {
  switch (t) {
  case kU8: return r.get<uint8_t>();
  case kU16: return r.get<uint16_t>();
  case kU32: return r.get<uint32_t>();
  default: return r.get<uint64_t>();
  }
}
int64_t readSigned(Reader &r, uint32_t t) {
  switch (t) {
  case kI8: return r.get<int8_t>();
  case kI16: return r.get<int16_t>();
  case kI32: return r.get<int32_t>();
  default: return r.get<int64_t>();
  }
}
double readFloat(Reader &r, uint32_t t) { return t == kF32 ? double(r.get<float>()) : r.get<double>(); }

// The least that one array element takes in the file.
uint64_t minBytes(uint32_t t) {
  switch (t) {
  case kU8: case kI8: case kBool: return 1;
  case kU16: case kI16: return 2;
  case kU32: case kI32: case kF32: return 4;
  default: return 8;
  }
}

MetaValue readValue(Reader &r, uint32_t t) {
  if (isUnsigned(t)) return readUnsigned(r, t);
  if (isSigned(t)) return readSigned(r, t);
  if (t == kF32 || t == kF64) return readFloat(r, t);
  if (t == kBool) return r.get<uint8_t>() != 0;
  if (t == kString) return r.str();
  if (t != kArray) throw std::runtime_error("gguf: bad value type");
  const uint32_t et = r.get<uint32_t>();
  const uint64_t n = r.get<uint64_t>();
  if (n > r.left() / minBytes(et)) throw std::runtime_error("gguf: truncated array");
  if (isUnsigned(et)) {
    std::vector<uint64_t> v(n);
    for (auto &x : v) x = readUnsigned(r, et);
    return v;
  }
  if (isSigned(et)) {
    std::vector<int64_t> v(n);
    for (auto &x : v) x = readSigned(r, et);
    return v;
  }
  if (et == kF32 || et == kF64) {
    std::vector<double> v(n);
    for (auto &x : v) x = readFloat(r, et);
    return v;
  }
  if (et == kString) {
    std::vector<std::string> v(n);
    for (auto &x : v) x = r.str();
    return v;
  }
  if (et == kBool) {
    std::vector<uint64_t> v(n);
    for (auto &x : v) x = r.get<uint8_t>();
    return v;
  }
  throw std::runtime_error("gguf: nested arrays are unsupported");
}

MappedFile mapFile(const std::string &path) {
  MappedFile f;
  f.path = path;
  f.fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
  if (f.fd < 0) throw std::runtime_error("cannot open " + path);
  struct stat st {};
  if (::fstat(f.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
    ::close(f.fd);
    throw std::runtime_error("not a non-empty regular file: " + path);
  }
  f.size = uint64_t(st.st_size);
  void *p = ::mmap(nullptr, f.size, PROT_READ, MAP_SHARED, f.fd, 0);
  if (p == MAP_FAILED) {
    ::close(f.fd);
    throw std::runtime_error("cannot mmap " + path);
  }
  f.base = static_cast<uint8_t *>(p);
  return f;
}

std::string splitPath(const std::string &first, uint64_t index, uint64_t count) {
  char tag[64];
  std::snprintf(tag, sizeof tag, "-%05llu-of-%05llu.gguf", (unsigned long long)1, (unsigned long long)count);
  const std::string tagStr(tag);
  if (first.size() < tagStr.size() || first.compare(first.size() - tagStr.size(), tagStr.size(), tagStr) != 0)
    throw std::runtime_error("split GGUF name does not end in " + tagStr);
  const size_t at = first.size() - tagStr.size();
  std::snprintf(tag, sizeof tag, "-%05llu-of-%05llu.gguf", (unsigned long long)index + 1, (unsigned long long)count);
  return first.substr(0, at) + tag;
}

} // namespace

GgufModel::GgufModel(const std::string &firstSplit) {
  try {
    files.push_back(mapFile(firstSplit));
    parse(0);
    const uint64_t count = hasMeta("split.count") ? metaU("split.count") : 1;
    for (uint64_t i = 1; i < count; ++i) {
      files.push_back(mapFile(splitPath(firstSplit, i, count)));
      parse(uint32_t(i));
    }
  } catch (...) {
    for (auto &f : files) {
      if (f.base) ::munmap(f.base, f.size);
      if (f.fd >= 0) ::close(f.fd);
    }
    throw;
  }
}

GgufModel::~GgufModel() {
  for (auto &f : files) {
    if (f.base) ::munmap(f.base, f.size);
    if (f.fd >= 0) ::close(f.fd);
  }
}

void GgufModel::parse(uint32_t fileIndex) {
  const MappedFile &f = files[fileIndex];
  Reader r{f.base, f.base + f.size};
  if (r.get<uint32_t>() != 0x46554747u) throw std::runtime_error("not a GGUF file: " + f.path);
  if (r.get<uint32_t>() != 3) throw std::runtime_error("unsupported GGUF version");
  const uint64_t nTensors = r.get<uint64_t>();
  const uint64_t nKv = r.get<uint64_t>();
  for (uint64_t i = 0; i < nKv; ++i) {
    std::string key = r.str();
    const uint32_t t = r.get<uint32_t>();
    MetaValue v = readValue(r, t);
    if (fileIndex == 0) {
      if (!metadata.emplace(std::move(key), std::move(v)).second)
        throw std::runtime_error("gguf: duplicate metadata key");
    } else if (!metadata.count(key)) {
      metadata.emplace(std::move(key), std::move(v));
    }
  }
  uint64_t alignment = 32;
  if (auto it = metadata.find("general.alignment"); it != metadata.end()) {
    if (auto p = std::get_if<uint64_t>(&it->second)) alignment = *p;
    else if (auto p = std::get_if<int64_t>(&it->second); p && *p > 0) alignment = uint64_t(*p);
    else throw std::runtime_error("gguf: alignment is not a power of two");
  }
  if (!std::has_single_bit(alignment) || alignment < 8)
    throw std::runtime_error("gguf: alignment must be a power of two >= 8");
  if (nTensors > uint64_t(r.end - r.p) / 24ull) throw std::runtime_error("gguf: truncated tensor table");
  std::vector<Tensor> pending;
  pending.reserve(size_t(nTensors));
  for (uint64_t i = 0; i < nTensors; ++i) {
    Tensor t;
    t.name = r.str();
    const uint32_t nd = r.get<uint32_t>();
    if (nd < 1 || nd > 4) throw std::runtime_error("gguf: tensor needs 1 to 4 dimensions: " + t.name);
    for (uint32_t d = 0; d < nd; ++d) {
      const uint64_t dim = r.get<uint64_t>();
      if (dim == 0) throw std::runtime_error("gguf: zero tensor dimension: " + t.name);
      t.dims.push_back(dim);
    }
    t.type = GgmlType(r.get<uint32_t>());
    t.offset = r.get<uint64_t>();
    t.file = fileIndex;
    pending.push_back(std::move(t));
  }
  const uint64_t headerEnd = uint64_t(r.p - f.base);
  uint64_t paddedHeader = 0;
  if (__builtin_add_overflow(headerEnd, alignment - 1, &paddedHeader))
    throw std::runtime_error("gguf: header alignment overflow");
  const uint64_t dataStart = (paddedHeader / alignment) * alignment;
  for (auto &t : pending) {
    if (t.offset % alignment != 0) throw std::runtime_error("gguf: misaligned tensor offset: " + t.name);
    const BlockShape s = blockShape(t.type);
    if (t.dims[0] % s.elements) throw std::runtime_error("row not a whole number of blocks: " + t.name);
    bool fits = !__builtin_mul_overflow(t.dims[0] / s.elements, s.bytes, &t.bytes);
    for (size_t d = 1; d < t.dims.size(); ++d) fits &= !__builtin_mul_overflow(t.bytes, t.dims[d], &t.bytes);
    fits &= !__builtin_add_overflow(t.offset, dataStart, &t.offset);
    if (!fits || t.offset > f.size || t.bytes > f.size - t.offset)
      throw std::runtime_error("tensor past end of file: " + t.name);
    t.data = f.base + t.offset;
    const std::string tname = t.name;
    if (!tensors.emplace(tname, std::move(t)).second)
      throw std::runtime_error("gguf: duplicate tensor: " + tname);
  }
}

const Tensor &GgufModel::tensor(const std::string &name) const {
  auto it = tensors.find(name);
  if (it == tensors.end()) throw std::runtime_error("missing tensor " + name);
  return it->second;
}

const Tensor &GgufModel::tensor(const std::string &name, const std::vector<uint64_t> &dims) const {
  const Tensor &t = tensor(name);
  if (t.dims == dims) return t;
  auto text = [](const std::vector<uint64_t> &shape) {
    std::string out;
    for (uint64_t d : shape) out += (out.empty() ? "" : " x ") + std::to_string(d);
    return out;
  };
  throw std::runtime_error(name + " has the shape " + text(t.dims) + ", not " + text(dims));
}

const Tensor *GgufModel::find(const std::string &name) const {
  auto it = tensors.find(name);
  return it == tensors.end() ? nullptr : &it->second;
}

const MetaValue &GgufModel::meta(const std::string &key) const {
  auto it = metadata.find(key);
  if (it == metadata.end()) throw std::runtime_error("missing metadata " + key);
  return it->second;
}

uint64_t GgufModel::metaU(const std::string &key) const {
  const MetaValue &v = meta(key);
  if (auto p = std::get_if<uint64_t>(&v)) return *p;
  if (auto p = std::get_if<int64_t>(&v)) {
    if (*p < 0) throw std::runtime_error("metadata integer is negative: " + key);
    return uint64_t(*p);
  }
  throw std::runtime_error("metadata not an integer: " + key);
}

double GgufModel::metaF(const std::string &key) const {
  const MetaValue &v = meta(key);
  if (auto p = std::get_if<double>(&v)) return *p;
  return double(metaU(key));
}

const std::vector<std::string> &GgufModel::metaStrings(const std::string &key) const {
  const MetaValue &v = meta(key);
  if (auto p = std::get_if<std::vector<std::string>>(&v)) return *p;
  throw std::runtime_error("metadata not a string array: " + key);
}

std::vector<uint64_t> GgufModel::metaUs(const std::string &key) const {
  const MetaValue &v = meta(key);
  if (auto p = std::get_if<std::vector<uint64_t>>(&v)) return *p;
  if (auto p = std::get_if<std::vector<int64_t>>(&v)) {
    std::vector<uint64_t> out;
    out.reserve(p->size());
    for (int64_t x : *p) {
      if (x < 0) throw std::runtime_error("metadata array has negative integer: " + key);
      out.push_back(uint64_t(x));
    }
    return out;
  }
  throw std::runtime_error("metadata not an integer array: " + key);
}

} // namespace q4e
