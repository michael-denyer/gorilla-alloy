#include "json.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace q4e {
namespace {

class JsonParser {
public:
  explicit JsonParser(const std::string &s, bool rejectDuplicateKeys = false)
      : s_(s), rejectDuplicateKeys_(rejectDuplicateKeys) {}

  JsonValue parse() {
    JsonValue v = parseValue(0);
    ws();
    if (i_ != s_.size()) throw std::runtime_error("unexpected trailing characters in JSON");
    return v;
  }

private:
  void ws() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\r' || s_[i_] == '\n')) ++i_;
  }

  char peek() {
    ws();
    if (i_ >= s_.size()) throw std::runtime_error("unexpected end of JSON");
    return s_[i_];
  }

  void expect(char c) {
    if (peek() != c) throw std::runtime_error(std::string("expected '") + c + "' in JSON");
    ++i_;
  }

  static void appendUtf8(uint32_t cp, std::string &out) {
    if (cp < 0x80) {
      out += char(cp);
    } else if (cp < 0x800) {
      out += char(0xC0 | (cp >> 6));
      out += char(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      out += char(0xE0 | (cp >> 12));
      out += char(0x80 | ((cp >> 6) & 0x3F));
      out += char(0x80 | (cp & 0x3F));
    } else {
      out += char(0xF0 | (cp >> 18));
      out += char(0x80 | ((cp >> 12) & 0x3F));
      out += char(0x80 | ((cp >> 6) & 0x3F));
      out += char(0x80 | (cp & 0x3F));
    }
  }

  uint32_t parseHex4() {
    if (i_ + 4 > s_.size()) throw std::runtime_error("truncated \\u escape in JSON");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = s_[i_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
      else if (c >= 'a' && c <= 'f') v |= uint32_t(10 + c - 'a');
      else if (c >= 'A' && c <= 'F') v |= uint32_t(10 + c - 'A');
      else throw std::runtime_error("invalid hex digit in \\u escape");
    }
    return v;
  }

  std::string parseString() {
    expect('"');
    std::string out;
    while (i_ < s_.size()) {
      const char c = s_[i_++];
      if (c == '"') return out;
      if (static_cast<unsigned char>(c) < 0x20) throw std::runtime_error("unescaped control character in JSON string");
      if (c != '\\') {
        out += c;
        continue;
      }
      if (i_ >= s_.size()) throw std::runtime_error("unterminated escape in JSON string");
      const char e = s_[i_++];
      switch (e) {
      case '"': out += '"'; break;
      case '\\': out += '\\'; break;
      case '/': out += '/'; break;
      case 'b': out += '\b'; break;
      case 'f': out += '\f'; break;
      case 'n': out += '\n'; break;
      case 'r': out += '\r'; break;
      case 't': out += '\t'; break;
      case 'u': {
        uint32_t cp = parseHex4();
        if (cp >= 0xD800 && cp <= 0xDBFF) {
          if (i_ + 6 <= s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
            i_ += 2;
            const uint32_t low = parseHex4();
            if (low < 0xDC00 || low > 0xDFFF) throw std::runtime_error("invalid UTF-16 surrogate pair");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
          } else {
            throw std::runtime_error("unpaired high surrogate in JSON");
          }
        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
          throw std::runtime_error("unpaired low surrogate in JSON");
        }
        appendUtf8(cp, out);
        break;
      }
      default: throw std::runtime_error("invalid escape sequence in JSON string");
      }
    }
    throw std::runtime_error("unterminated JSON string");
  }

  JsonValue parseNumber() {
    ws();
    const size_t start = i_;
    bool isFloat = false;
    if (i_ < s_.size() && s_[i_] == '-') ++i_;
    if (i_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[i_])))
      throw std::runtime_error("invalid JSON number");
    if (s_[i_] == '0') {
      ++i_;
    } else {
      while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
    }
    if (i_ < s_.size() && s_[i_] == '.') {
      isFloat = true;
      ++i_;
      if (i_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[i_])))
        throw std::runtime_error("invalid fraction in JSON number");
      while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
    }
    if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
      isFloat = true;
      ++i_;
      if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
      if (i_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[i_])))
        throw std::runtime_error("invalid exponent in JSON number");
      while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
    }
    const std::string tok = s_.substr(start, i_ - start);
    JsonValue v;
    v.type = JsonValue::Type::Number;
    char *end = nullptr;
    errno = 0;
    v.num = std::strtod(tok.c_str(), &end);
    if (end != tok.c_str() + tok.size() || !std::isfinite(v.num))
      throw std::runtime_error("out-of-range JSON number");
    if (!isFloat) {
      errno = 0;
      char *iend = nullptr;
      const long long iv = std::strtoll(tok.c_str(), &iend, 10);
      if (errno == 0 && iend == tok.c_str() + tok.size()) {
        v.isInt = true;
        v.i64 = int64_t(iv);
      }
    }
    return v;
  }

  JsonValue parseValue(int depth) {
    if (depth > kMaxJsonDepth) throw std::runtime_error("JSON nesting too deep");
    if (++nodes_ > kMaxJsonNodes) throw std::runtime_error("JSON has too many values");
    const char c = peek();
    if (c == '"') {
      JsonValue v;
      v.type = JsonValue::Type::String;
      v.str = parseString();
      return v;
    }
    if (c == '{') {
      ++i_;
      JsonValue v;
      v.type = JsonValue::Type::Object;
      if (peek() == '}') {
        ++i_;
        return v;
      }
      for (;;) {
        const std::string key = parseString();
        expect(':');
        JsonValue val = parseValue(depth + 1);
        auto it = v.obj.find(key);
        if (it != v.obj.end()) {
          if (rejectDuplicateKeys_) throw std::runtime_error("duplicate JSON object key: " + key);
          it->second = std::move(val);
        } else {
          v.obj.emplace(key, std::move(val));
        }
        const char next = peek();
        if (next == ',') {
          ++i_;
          continue;
        }
        if (next == '}') {
          ++i_;
          return v;
        }
        throw std::runtime_error("expected ',' or '}' in JSON object");
      }
    }
    if (c == '[') {
      ++i_;
      JsonValue v;
      v.type = JsonValue::Type::Array;
      if (peek() == ']') {
        ++i_;
        return v;
      }
      for (;;) {
        v.arr.push_back(parseValue(depth + 1));
        const char next = peek();
        if (next == ',') {
          ++i_;
          continue;
        }
        if (next == ']') {
          ++i_;
          return v;
        }
        throw std::runtime_error("expected ',' or ']' in JSON array");
      }
    }
    if (c == 't' && s_.compare(i_, 4, "true") == 0) {
      i_ += 4;
      JsonValue v;
      v.type = JsonValue::Type::Bool;
      v.b = true;
      return v;
    }
    if (c == 'f' && s_.compare(i_, 5, "false") == 0) {
      i_ += 5;
      JsonValue v;
      v.type = JsonValue::Type::Bool;
      v.b = false;
      return v;
    }
    if (c == 'n' && s_.compare(i_, 4, "null") == 0) {
      i_ += 4;
      return JsonValue{};
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parseNumber();
    throw std::runtime_error("unexpected token in JSON");
  }

  const std::string &s_;
  size_t i_ = 0;
  size_t nodes_ = 0;
  bool rejectDuplicateKeys_ = false;
};

} // namespace

// s with every byte sequence that is not UTF-8 replaced by U+FFFD. Tokens hold bytes, so
// max_tokens can cut a character, and sampling can follow half of one with something else.
std::string validUtf8(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    const unsigned char lead = static_cast<unsigned char>(s[i]);
    const size_t length = lead < 0x80                    ? 1
                          : lead >= 0xC2 && lead <= 0xDF ? 2
                          : (lead & 0xF0) == 0xE0        ? 3
                          : lead >= 0xF0 && lead <= 0xF4 ? 4
                                                         : 0;
    // The second byte's range rules out overlong forms, surrogates and values past U+10FFFF.
    unsigned char low = lead == 0xE0 ? 0xA0 : lead == 0xF0 ? 0x90 : 0x80;
    unsigned char high = lead == 0xED ? 0x9F : lead == 0xF4 ? 0x8F : 0xBF;
    size_t have = 1;
    while (have < length && i + have < s.size()) {
      const unsigned char next = static_cast<unsigned char>(s[i + have]);
      if (next < low || next > high) break;
      low = 0x80, high = 0xBF;
      ++have;
    }
    if (have == length) out.append(s, i, have);
    else out += "\xEF\xBF\xBD";
    i += have;
  }
  return out;
}

JsonValue parseJson(const std::string &text, bool rejectDuplicateKeys) {
  return JsonParser(text, rejectDuplicateKeys).parse();
}

static inline void appendJsonByte(std::string &out, unsigned char c) {
  switch (c) {
  case '"': out += "\\\""; break;
  case '\\': out += "\\\\"; break;
  case '\b': out += "\\b"; break;
  case '\f': out += "\\f"; break;
  case '\n': out += "\\n"; break;
  case '\r': out += "\\r"; break;
  case '\t': out += "\\t"; break;
  default:
    if (c < 0x20) {
      char buf[7];
      std::snprintf(buf, sizeof buf, "\\u%04x", unsigned(c));
      out += buf;
    } else {
      out += char(c);
    }
    break;
  }
}

std::string jsonEscape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out += '"';
  for (size_t i = 0; i < s.size();) {
    const unsigned char lead = static_cast<unsigned char>(s[i]);
    if (lead < 0x80) {
      appendJsonByte(out, lead);
      ++i;
      continue;
    }
    const size_t length = lead >= 0xC2 && lead <= 0xDF ? 2
                          : (lead & 0xF0) == 0xE0        ? 3
                          : lead >= 0xF0 && lead <= 0xF4 ? 4
                                                         : 0;
    unsigned char low = lead == 0xE0 ? 0xA0 : lead == 0xF0 ? 0x90 : 0x80;
    unsigned char high = lead == 0xED ? 0x9F : lead == 0xF4 ? 0x8F : 0xBF;
    size_t have = 1;
    while (have < length && i + have < s.size()) {
      const unsigned char next = static_cast<unsigned char>(s[i + have]);
      if (next < low || next > high) break;
      low = 0x80, high = 0xBF;
      ++have;
    }
    if (have == length) out.append(s.data() + i, have);
    else out += "\xEF\xBF\xBD";
    i += have;
  }
  out += '"';
  return out;
}

size_t completeUtf8Prefix(std::string_view s) {
  const size_t n = s.size();
  if (n == 0) return 0;
  // Walk back up to 3 bytes looking for a leading byte.
  size_t i = n;
  size_t back = 0;
  while (i > 0 && back < 4) {
    const unsigned char b = static_cast<unsigned char>(s[i - 1]);
    if ((b & 0xC0) != 0x80) {
      size_t expected = 1;
      if ((b & 0x80) == 0) expected = 1;
      else if ((b & 0xE0) == 0xC0) expected = 2;
      else if ((b & 0xF0) == 0xE0) expected = 3;
      else if ((b & 0xF8) == 0xF0) expected = 4;
      else return n; // invalid byte: do not stall
      const size_t have = n - (i - 1);
      return have < expected ? (i - 1) : n;
    }
    --i;
    ++back;
  }
  return n;
}

std::string toLowerAscii(std::string s) {
  for (char &c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

} // namespace q4e
