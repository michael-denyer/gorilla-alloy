// Feeds arbitrary bytes to the JSON, UTF-8, and HTTP parsers in src/json.cpp and src/http.cpp.
#include "../src/http.hpp"
#include "../src/json.hpp"

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <string>

namespace {

bool isStrictUtf8(const std::string &s) {
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80) {
      ++i;
      continue;
    }
    if (b0 >= 0xC2 && b0 <= 0xDF) {
      if (i + 1 >= s.size()) return false;
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      if ((b1 & 0xC0) != 0x80) return false;
      i += 2;
      continue;
    }
    if (b0 >= 0xE0 && b0 <= 0xEF) {
      if (i + 2 >= s.size()) return false;
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
      const unsigned char lo = b0 == 0xE0 ? 0xA0 : 0x80;
      const unsigned char hi = b0 == 0xED ? 0x9F : 0xBF;
      if (b1 < lo || b1 > hi || (b2 & 0xC0) != 0x80) return false;
      i += 3;
      continue;
    }
    if (b0 >= 0xF0 && b0 <= 0xF4) {
      if (i + 3 >= s.size()) return false;
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
      const unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
      const unsigned char lo = b0 == 0xF0 ? 0x90 : 0x80;
      const unsigned char hi = b0 == 0xF4 ? 0x8F : 0xBF;
      if (b1 < lo || b1 > hi || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return false;
      i += 4;
      continue;
    }
    return false;
  }
  return true;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const std::string input(reinterpret_cast<const char *>(data), size);

  // 1. validUtf8 must always produce valid UTF-8 and be idempotent.
  const std::string clean = q4e::validUtf8(input);
  if (!isStrictUtf8(clean)) std::abort();
  if (q4e::validUtf8(clean) != clean) std::abort();

  // 2. jsonEscape must round-trip through parseJson back to validUtf8(input).
  const std::string escaped = q4e::jsonEscape(input);
  const q4e::JsonValue roundTrip = q4e::parseJson(escaped);
  if (!roundTrip.isString() || roundTrip.str != clean) std::abort();

  // 3. completeUtf8Prefix must stay within bounds and never split a valid codepoint.
  const size_t prefixLen = q4e::completeUtf8Prefix(input);
  if (prefixLen > input.size()) std::abort();
  if (!clean.empty()) {
    const size_t cut = size_t(data[0]) % (clean.size() + 1);
    const size_t validCut = q4e::completeUtf8Prefix(clean.substr(0, cut));
    if (validCut > cut) std::abort();
    if (!isStrictUtf8(clean.substr(0, validCut)) || !isStrictUtf8(clean.substr(validCut))) std::abort();
  }

  // 4. parseJson on raw bytes.
  try {
    (void)q4e::parseJson(input);
  } catch (const std::exception &) {
  }

  // 5. Chunked transfer-encoding decoder on raw bytes.
  {
    std::string raw = input;
    std::string out;
    q4e::HttpError err{};
    if (q4e::decodeChunkedBody(raw, 0, out, err)) {
      if (out.size() > q4e::kMaxBodyBytes) std::abort();
    } else if (err.message.empty()) {
      std::abort();
    }
  }

  // 6. HTTP request header parser on raw bytes.
  {
    q4e::HttpRequest req;
    q4e::HttpError err{};
    (void)q4e::parseHttpRequestHeader(input, req, err);
  }

  return 0;
}
