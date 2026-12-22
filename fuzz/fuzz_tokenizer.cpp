// Encodes the input as prompt text with a small, well-formed vocabulary, and decodes it again.
#include "make_tokenizer.hpp"

namespace {

// A byte as the vocabulary spells it: GPT-2 moves the 68 bytes that do not print to U+0100 and up.
std::string spell(int byte) {
  const auto prints = [](int b) { return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xFF && b != 0xAD); };
  int cp = byte;
  if (!prints(byte)) {
    cp = 0x100;
    for (int b = 0; b < byte; ++b) cp += !prints(b);
  }
  if (cp < 0x80) return {char(cp)};
  return {char(0xC0 | (cp >> 6)), char(0x80 | (cp & 0x3F))};
}

q4e::Tokenizer wellFormed() {
  std::vector<std::string> tokens, merges;
  for (int byte = 0; byte < 256; ++byte) tokens.push_back(spell(byte));
  const auto merge = [&](const std::string &left, const std::string &right) {
    merges.push_back(left + " " + right);
    tokens.push_back(left + right);
  };
  const std::string space = spell(' '), newline = spell('\n');
  merge("h", "e");
  merge(space, "t");
  merge(space + "t", "he");
  merge("l", "l");
  merge("a", "a");
  merge("aa", "aa");
  merge(newline, newline);
  merge(spell(0xE6), spell(0x97));
  std::vector<uint64_t> types(tokens.size(), 1);
  for (const char *special : {"<|im_start|>", "<|im_end|>", "<|im"}) {
    tokens.push_back(special);
    types.push_back(3);
  }
  return fuzz::makeTokenizer(tokens, types, merges);
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  static const q4e::Tokenizer tokenizer = wellFormed();
  const std::string text(reinterpret_cast<const char *>(data), size);
  // Every byte is in this vocabulary, so any text must encode, and must come back unchanged.
  std::string decoded;
  for (uint32_t token : tokenizer.encode(text)) decoded += tokenizer.decode(token);
  if (decoded != text) std::abort();
  return 0;
}
