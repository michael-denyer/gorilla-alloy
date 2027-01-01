// Feeds arbitrary bytes to parseChatRequest() in src/chat.mm.
#include "../src/chat.hpp"

#include <cstdint>
#include <exception>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const std::string input(reinterpret_cast<const char *>(data), size);
  try {
    (void)q4e::parseChatRequest(input, "qwen4");
  } catch (const std::exception &) {
  }
  return 0;
}
