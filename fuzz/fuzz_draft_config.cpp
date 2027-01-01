// Feeds arbitrary bytes as a sibling config.json to loadDraftConfig().
#include "../src/draft_config.hpp"
#include "memory_file.hpp"

#include <cstdint>
#include <exception>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const fuzz::MemoryFile file(data, size);
  try {
    (void)q4e::loadDraftConfig("fuzz.safetensors");
  } catch (const std::exception &) {
  }
  return 0;
}
