#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace q4e {

inline constexpr int kMaxJsonDepth = 64;
inline constexpr size_t kMaxJsonNodes = 100000;

struct JsonValue {
  enum class Type { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool b = false;
  double num = 0.0;
  int64_t i64 = 0;
  bool isInt = false;
  std::string str;
  std::vector<JsonValue> arr;
  std::map<std::string, JsonValue> obj;

  bool isNull() const { return type == Type::Null; }
  bool isBool() const { return type == Type::Bool; }
  bool isNumber() const { return type == Type::Number; }
  bool isString() const { return type == Type::String; }
  bool isArray() const { return type == Type::Array; }
  bool isObject() const { return type == Type::Object; }

  const JsonValue *get(const std::string &key) const {
    if (type != Type::Object) return nullptr;
    auto it = obj.find(key);
    return it == obj.end() ? nullptr : &it->second;
  }
};

// Throws unless `text` is one JSON value.
JsonValue parseJson(const std::string &text, bool rejectDuplicateKeys = false);
// `s` with every byte sequence that is not UTF-8 replaced by U+FFFD.
std::string validUtf8(const std::string &s);
// `s` as a JSON string, with its quotes.
std::string jsonEscape(std::string_view s);

// Returns the longest prefix length of `s` that ends on a complete UTF-8 codepoint.
size_t completeUtf8Prefix(std::string_view s);
std::string toLowerAscii(std::string s);

} // namespace q4e
