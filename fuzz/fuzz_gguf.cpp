// Reads the input as a GGUF file.
#include "../src/gguf.hpp"
#include "memory_file.hpp"

namespace {

// The kernels read a tensor by its dims, so they must describe exactly the bytes in the file.
void checkTensor(const q4e::GgufModel &model, const q4e::Tensor &t) {
  const q4e::MappedFile &file = model.files[t.file];
  fuzz::checkInside(file.base, file.size, t.data, t.bytes);
  if (t.dims.empty()) std::abort();
  const q4e::BlockShape block = q4e::blockShape(t.type);
  std::vector<uint64_t> blocks = t.dims;
  blocks[0] /= block.elements;
  if (fuzz::tensorBytes(block.bytes, blocks) != t.bytes) std::abort();
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const fuzz::MemoryFile file(data, size);
  try {
    // The name lets split.count = 2 through, so the input is also parsed as its own second split.
    const q4e::GgufModel model("fuzz-00001-of-00002.gguf");
    for (const auto &[name, tensor] : model.tensors) checkTensor(model, tensor);
  } catch (const std::exception &) {
    // Every caller reports this and exits, so it is how a bad file should end.
  }
  return 0;
}
