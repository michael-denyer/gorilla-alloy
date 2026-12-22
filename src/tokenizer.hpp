#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4e {

class GgufModel;

// Byte-level BPE as the model's tokenizer.json specifies it: the Qwen split
// regex, ignore_merges (a pre-token that is itself a vocabulary entry is
// emitted whole), and special tokens matched literally before splitting.
class Tokenizer {
public:
  explicit Tokenizer(const GgufModel &model);

  std::vector<uint32_t> encode(const std::string &text) const;
  // As encode, but the tokens that separate turns and documents are plain text.
  std::vector<uint32_t> encodeMessage(const std::string &text) const;
  std::string decode(uint32_t token) const; // raw bytes of one token
  uint32_t id(const std::string &token) const;
  size_t size() const { return vocab_.size(); }

  // Exposed for tests.
  static std::vector<std::string> preTokenize(const std::string &text);

private:
  std::vector<uint32_t> encode(const std::string &text, const std::vector<std::string> &specials) const;
  void encodeWord(const std::string &word, std::vector<uint32_t> &out) const;

  std::vector<std::string> vocab_;                  // byte-level strings
  std::vector<std::string> bytes_;                  // decoded bytes per token
  std::unordered_map<std::string, uint32_t> ids_;
  std::unordered_map<std::string, uint32_t> mergeRank_; // "a b" -> rank
  std::vector<std::string> specials_;               // longest first
  std::vector<std::string> messageSpecials_;        // those that encodeMessage matches
  std::string byteToUnicode_[256];
};

// Appends a turn of the chat template. `text` can neither end the turn nor begin another.
void appendTurn(const Tokenizer &tok, const std::string &role, const std::string &text, std::vector<uint32_t> &out);

// A user message in the chat template with reasoning effort off, as the bench
// sends it (docs/spec/reference_setup.md §2.3).
std::vector<uint32_t> chatTokens(const Tokenizer &tok, const std::string &text);

} // namespace q4e
