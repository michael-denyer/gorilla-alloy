// Builds a tokenizer from a vocabulary in memory. The tokenizer only reads one from a GGUF model.
#pragma once

#include "../src/gguf.hpp"
#include "../src/tokenizer.hpp"
#include "memory_file.hpp"

#include <string>
#include <vector>

namespace fuzz {

inline q4e::Tokenizer makeTokenizer(const std::vector<std::string> &tokens, const std::vector<uint64_t> &types,
                                    const std::vector<std::string> &merges) {
  const uint8_t emptyGguf[24] = {'G', 'G', 'U', 'F', 3};
  const MemoryFile file(emptyGguf, sizeof emptyGguf);
  q4e::GgufModel model("empty.gguf");
  model.metadata["tokenizer.ggml.tokens"] = tokens;
  model.metadata["tokenizer.ggml.token_type"] = types;
  model.metadata["tokenizer.ggml.merges"] = merges;
  return q4e::Tokenizer(model);
}

} // namespace fuzz
