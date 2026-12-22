// Reads the input as a .safetensors file.
#include "../src/safetensors.hpp"
#include "memory_file.hpp"

namespace {

void checkEntry(const q4e::Safetensors &file, const q4e::Safetensors::Entry &e) {
  fuzz::checkInside(file.base(), file.size(), e.data, e.bytes);
  // The draft model sizes its matrices by shape and copies them by bytes, so the two must agree.
  if (e.dtype == "BF16" && fuzz::tensorBytes(2, e.shape) != e.bytes) std::abort();
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const fuzz::MemoryFile file(data, size);
  try {
    const q4e::Safetensors weights("fuzz.safetensors");
    for (const auto &[name, entry] : weights.tensors()) checkEntry(weights, entry);
  } catch (const std::exception &) {
    // Every caller reports this and exits, so it is how a bad file should end.
  }
  return 0;
}
