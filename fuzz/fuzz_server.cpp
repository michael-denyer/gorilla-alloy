// Feeds arbitrary bytes to the JSON, UTF-8, and HTTP parsers in src/json.cpp and src/http.cpp.
#include "../src/http.hpp"
#include "../src/json.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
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

// Decodes a chunked body with none of the code in src/http.cpp, and returns false for one that it must
// refuse. Like src/http.cpp it allows spaces, tabs and a lone CR or LF around a size, ignores what an
// extension holds, and stops at the chunk of size 0 without reading what follows.
bool referenceChunks(const std::string &s, std::string &out) {
  const std::string digits = "0123456789abcdef", blank = " \t\r\n";
  size_t pos = 0;
  for (;;) {
    const size_t crlf = s.find("\r\n", pos);
    if (crlf == std::string::npos) return false;
    const std::string line = s.substr(pos, std::min(s.find(';', pos), crlf) - pos);
    const size_t first = line.find_first_not_of(blank);
    if (first == std::string::npos) return false;
    size_t length = 0;
    for (size_t i = first; i <= line.find_last_not_of(blank); ++i) {
      const char c = line[i] >= 'A' && line[i] <= 'F' ? char(line[i] - 'A' + 'a') : line[i];
      const size_t digit = digits.find(c);
      if (digit == std::string::npos) return false;
      length = length * 16 + digit;
      if (length > s.size()) return false;
    }
    pos = crlf + 2;
    if (length == 0) return true;
    if (s.size() - pos < length + 2 || s.compare(pos + length, 2, "\r\n") != 0) return false;
    out.append(s, pos, length);
    pos += length + 2;
  }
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
      std::string want;
      if (!referenceChunks(input, want) || out != want) std::abort();
    } else if (err.message.empty()) {
      std::abort();
    }
  }

  // 6. A valid chunked body that arrives in pieces must decode to the bytes it carries.
  {
    std::string wire;
    for (size_t pos = 0; pos < size;) {
      const size_t length = std::min(size - pos, size_t(1) + data[pos] % 40);
      char line[24];
      std::snprintf(line, sizeof line, "%zx\r\n", length);
      wire.append(line).append(input, pos, length).append("\r\n");
      pos += length;
    }
    wire += "0\r\n\r\n";
    const size_t step = size ? size_t(1) + data[0] % 50 : 1;
    size_t sent = 0;
    auto readMore = [&](std::string &buf) {
      const size_t n = std::min(step, wire.size() - sent);
      buf.append(wire, sent, n);
      sent += n;
      return n > 0;
    };
    std::string raw, out;
    q4e::HttpError err{};
    if (!q4e::decodeChunkedBody(raw, 0, out, err, readMore) || out != input) std::abort();
  }

  // 7. HTTP request header parser on raw bytes.
  {
    q4e::HttpRequest req;
    q4e::HttpError err{};
    (void)q4e::parseHttpRequestHeader(input, req, err);
  }

  return 0;
}
