// Builds a tokenizer from an arbitrary vocabulary, as a model file can hold, and encodes with it.
#include "make_tokenizer.hpp"

#include <fuzzer/FuzzedDataProvider.h>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  FuzzedDataProvider input(data, size);
  const auto strings = [&] {
    std::vector<std::string> v(input.ConsumeIntegralInRange(0, 8));
    for (std::string &s : v) s = input.ConsumeRandomLengthString(8);
    return v;
  };
  const std::vector<std::string> tokens = strings(), merges = strings();
  // Drawn on its own, so the two arrays can differ in length.
  std::vector<uint64_t> types(input.ConsumeIntegralInRange(0, 8));
  for (uint64_t &type : types) type = input.ConsumeIntegralInRange(1, 4);
  try {
    fuzz::makeTokenizer(tokens, types, merges).encode(input.ConsumeRemainingBytesAsString());
  } catch (const std::exception &) {
    // Every caller reports this and exits, so it is how a bad vocabulary should end.
  }
  return 0;
}
