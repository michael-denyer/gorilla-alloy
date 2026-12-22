// POSIX-socket OpenAI-compatible HTTP/1.1 server for gorilla-alloy.
#include "server.hpp"

#include "draft.hpp"
#include "engine.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "speculate.hpp"
#include "tokenizer.hpp"

#import <Foundation/Foundation.h>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace q4e {
namespace {

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 16 * 1024 * 1024;
constexpr int kIoTimeoutSec = 30; // without progress by the client; not applied while generating
constexpr int kMaxJsonDepth = 64;
constexpr size_t kMaxModelBytes = 1024; // every chunk of a stream repeats the name
constexpr uint32_t kDefaultMaxTokens = 512;

volatile sig_atomic_t gStopRequested = 0;

// The first signal lets the requests in progress finish, the second one does not.
void handleSignal(int signal) {
  if (gStopRequested) ::_exit(128 + signal);
  gStopRequested = 1;
}

std::string gCorsHeader; // of every reply; set before the first connection

// ------------------------------------------------------------------ JSON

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

class JsonParser {
public:
  explicit JsonParser(const std::string &s) : s_(s) {}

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
    if (errno == ERANGE || end != tok.c_str() + tok.size() || !std::isfinite(v.num))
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
        v.obj[key] = parseValue(depth + 1);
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
};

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

std::string jsonEscape(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 2);
  out += '"';
  for (unsigned char c : validUtf8(s)) {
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
  out += '"';
  return out;
}

std::string fmtDouble(double x, int digits = 3) {
  if (!std::isfinite(x)) return "0";
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.*f", digits, x);
  return buf;
}

// ------------------------------------------------------------------ UTF-8 helper

// Returns the longest prefix length of `s` that ends on a complete UTF-8 codepoint.
size_t completeUtf8Prefix(const std::string &s) {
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

// ------------------------------------------------------------------ HTTP helpers

struct HttpRequest {
  std::string method;
  std::string path;
  std::string query;
  std::string version;
  std::map<std::string, std::string> headers; // lowercased keys
  std::string body;
};

struct HttpError {
  int status;
  std::string type;
  std::string message;
};

const char *statusText(int code) {
  switch (code) {
  case 200: return "OK";
  case 204: return "No Content";
  case 400: return "Bad Request";
  case 403: return "Forbidden";
  case 404: return "Not Found";
  case 405: return "Method Not Allowed";
  case 413: return "Payload Too Large";
  case 500: return "Internal Server Error";
  case 503: return "Service Unavailable";
  default: return "Error";
  }
}

// Sends all of it. Waits for a client that reads slowly, but gives up on one that has
// stopped: kIoTimeoutSec without progress.
bool sendAll(int fd, const char *data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    const ssize_t n = ::send(fd, data + sent, len - sent, 0);
    if (n > 0) {
      sent += size_t(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && errno == EAGAIN) {
      struct pollfd pfd {fd, POLLOUT, 0};
      const int ready = ::poll(&pfd, 1, kIoTimeoutSec * 1000);
      if (ready > 0 || (ready < 0 && errno == EINTR)) continue;
    }
    return false;
  }
  return true;
}

bool sendAll(int fd, const std::string &s) { return sendAll(fd, s.data(), s.size()); }

// Buffered stream output with a read offset, so a slow client does not cause O(N^2) shifts.
struct SendQueue {
  std::string buf;
  size_t off = 0;

  void append(const std::string &s) { buf += s; }
  const char *data() const { return buf.data() + off; }
  size_t size() const { return buf.size() - off; }

  // Sends what the socket takes now and leaves the rest buffered. False once the client is
  // gone, or so far behind that the rest passes kMaxBodyBytes.
  bool sendReady(int fd) {
    if (off < buf.size()) {
      const ssize_t n = ::send(fd, data(), size(), 0);
      if (n > 0) {
        off += size_t(n);
        if (off == buf.size()) {
          buf.clear();
          off = 0;
        } else if (off >= buf.size() / 2) {
          buf.erase(0, off);
          off = 0;
        }
      } else if (n < 0 && errno != EAGAIN && errno != EINTR) {
        return false;
      }
    }
    return size() <= kMaxBodyBytes;
  }

  bool flush(int fd) const { return sendAll(fd, data(), size()); }
};

// Whether the client has closed the connection. One that only ends its sending side, as `nc`
// does after piped input, looks the same.
bool clientGone(int fd) {
  struct pollfd pfd {fd, POLLIN, 0}; // macOS reports POLLHUP only when POLLIN is asked for
  return ::poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLHUP | POLLERR)) != 0;
}

void sendJson(int fd, int status, const std::string &body) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << status << " " << statusText(status) << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << gCorsHeader
      << "Connection: close\r\n\r\n"
      << body;
  sendAll(fd, oss.str());
}

std::string errorBody(const std::string &type, const std::string &message) {
  return "{\"error\":{\"message\":" + jsonEscape(message) + ",\"type\":" + jsonEscape(type) + "}}";
}

void sendError(int fd, int status, const std::string &type, const std::string &message) {
  sendJson(fd, status, errorBody(type, message));
}

std::string toLowerAscii(std::string s) {
  for (char &c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string trimAscii(const std::string &s) {
  size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
  return s.substr(a, b - a);
}

bool readSome(int fd, std::string &buf) {
  char tmp[8192];
  for (;;) {
    const ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
    if (n > 0) {
      buf.append(tmp, size_t(n));
      return true;
    }
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
}

bool decodeChunkedBody(int fd, std::string &raw, size_t pos, std::string &out, HttpError &err) {
  out.clear();
  for (;;) {
    size_t crlf = raw.find("\r\n", pos);
    while (crlf == std::string::npos) {
      if (raw.size() - pos > 128) {
        err = {400, "invalid_request_error", "malformed chunk header"};
        return false;
      }
      if (!readSome(fd, raw)) {
        err = {400, "invalid_request_error", "unexpected EOF in chunked body"};
        return false;
      }
      crlf = raw.find("\r\n", pos);
    }
    std::string sizeLine = raw.substr(pos, crlf - pos);
    const size_t semi = sizeLine.find(';');
    if (semi != std::string::npos) sizeLine.resize(semi);
    sizeLine = trimAscii(sizeLine);
    if (sizeLine.empty()) {
      err = {400, "invalid_request_error", "empty chunk size"};
      return false;
    }
    char *end = nullptr;
    errno = 0;
    const unsigned long long chunkSize = std::strtoull(sizeLine.c_str(), &end, 16);
    if (errno == ERANGE || end != sizeLine.c_str() + sizeLine.size()) {
      err = {400, "invalid_request_error", "invalid chunk size"};
      return false;
    }
    pos = crlf + 2;
    if (chunkSize == 0) return true;
    if (chunkSize > kMaxBodyBytes - out.size()) {
      err = {413, "invalid_request_error", "request body exceeds maximum size"};
      return false;
    }
    while (raw.size() < pos + chunkSize + 2) {
      if (!readSome(fd, raw)) {
        err = {400, "invalid_request_error", "unexpected EOF in chunk payload"};
        return false;
      }
    }
    out.append(raw, pos, size_t(chunkSize));
    if (raw[pos + chunkSize] != '\r' || raw[pos + chunkSize + 1] != '\n') {
      err = {400, "invalid_request_error", "missing CRLF after chunk payload"};
      return false;
    }
    pos += size_t(chunkSize) + 2;
  }
}

bool readHttpRequest(int fd, HttpRequest &req, HttpError &err) {
  std::string raw;
  size_t headerEnd = std::string::npos;
  while ((headerEnd = raw.find("\r\n\r\n")) == std::string::npos) {
    if (raw.size() > kMaxHeaderBytes) {
      err = {400, "invalid_request_error", "HTTP headers too large"};
      return false;
    }
    if (!readSome(fd, raw)) {
      err = {400, "invalid_request_error", "empty or truncated HTTP request"};
      return false;
    }
  }
  const std::string headerBlock = raw.substr(0, headerEnd);
  size_t lineStart = 0;
  size_t lineEnd = headerBlock.find("\r\n");
  const std::string requestLine = headerBlock.substr(0, lineEnd);
  {
    std::istringstream iss(requestLine);
    std::string target;
    if (!(iss >> req.method >> target >> req.version)) {
      err = {400, "invalid_request_error", "malformed HTTP request line"};
      return false;
    }
    const size_t q = target.find('?');
    if (q == std::string::npos) {
      req.path = target;
    } else {
      req.path = target.substr(0, q);
      req.query = target.substr(q + 1);
    }
  }
  if (lineEnd != std::string::npos) {
    lineStart = lineEnd + 2;
    while (lineStart < headerBlock.size()) {
      lineEnd = headerBlock.find("\r\n", lineStart);
      const std::string line =
          lineEnd == std::string::npos ? headerBlock.substr(lineStart) : headerBlock.substr(lineStart, lineEnd - lineStart);
      const size_t colon = line.find(':');
      if (colon != std::string::npos) {
        req.headers[toLowerAscii(trimAscii(line.substr(0, colon)))] = trimAscii(line.substr(colon + 1));
      }
      if (lineEnd == std::string::npos) break;
      lineStart = lineEnd + 2;
    }
  }

  const size_t bodyStart = headerEnd + 4;
  bool chunked = false;
  if (auto it = req.headers.find("transfer-encoding"); it != req.headers.end()) {
    if (toLowerAscii(it->second).find("chunked") != std::string::npos) chunked = true;
  }
  if (chunked) {
    if (auto it = req.headers.find("expect"); it != req.headers.end() && toLowerAscii(it->second) == "100-continue") {
      sendAll(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    }
    return decodeChunkedBody(fd, raw, bodyStart, req.body, err);
  }

  size_t contentLength = 0;
  if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
    char *end = nullptr;
    errno = 0;
    const unsigned long long n = std::strtoull(it->second.c_str(), &end, 10);
    if (errno == ERANGE || end != it->second.c_str() + it->second.size()) {
      err = {400, "invalid_request_error", "invalid Content-Length"};
      return false;
    }
    if (n > kMaxBodyBytes) {
      err = {413, "invalid_request_error", "request body exceeds maximum size"};
      return false;
    }
    contentLength = size_t(n);
  }
  if (auto it = req.headers.find("expect"); it != req.headers.end() && toLowerAscii(it->second) == "100-continue") {
    sendAll(fd, "HTTP/1.1 100 Continue\r\n\r\n");
  }
  while (raw.size() < bodyStart + contentLength) {
    if (!readSome(fd, raw)) {
      err = {400, "invalid_request_error", "unexpected EOF while reading request body"};
      return false;
    }
  }
  req.body = raw.substr(bodyStart, contentLength);
  return true;
}

// ------------------------------------------------------------------ Chat request & template

struct ChatMessage {
  std::string role;
  std::string content;
  std::string reasoningContent;
};

struct ChatRequest {
  std::string model;
  std::vector<ChatMessage> messages;
  uint32_t maxTokens = kDefaultMaxTokens;
  SamplingParams sampling;
  bool hasSeed = false;
  bool stream = false;
  std::vector<std::string> stop;
  std::string reasoningEffort = "off"; // off | low | high | xhigh
};

std::string normalizeEffort(const std::string &raw) {
  const std::string s = toLowerAscii(raw);
  if (s == "none" || s == "off") return "off";
  if (s == "minimal" || s == "low") return "low";
  if (s == "medium" || s == "high") return "high";
  if (s == "max" || s == "xhigh") return "xhigh";
  throw std::runtime_error("unsupported reasoning_effort: " + raw);
}

std::string extractContent(const JsonValue &v) {
  if (v.isNull()) return "";
  if (v.isString()) return v.str;
  if (v.isArray()) {
    std::string out;
    for (const JsonValue &part : v.arr) {
      if (!part.isObject()) throw std::runtime_error("message content array elements must be objects");
      if (const JsonValue *t = part.get("text"); t && t->isString()) out += t->str;
    }
    return out;
  }
  throw std::runtime_error("message content must be a string or array of text parts");
}

ChatRequest parseChatRequest(const std::string &body, const std::string &defaultModel) {
  const JsonValue root = JsonParser(body).parse();
  if (!root.isObject()) throw std::runtime_error("request body must be a JSON object");

  ChatRequest req;
  req.model = defaultModel;
  if (const JsonValue *m = root.get("model"); m && !m->isNull()) {
    if (!m->isString()) throw std::runtime_error("model must be a string");
    if (m->str.size() > kMaxModelBytes) throw std::runtime_error("model is too long");
    req.model = m->str;
  }

  const JsonValue *msgs = root.get("messages");
  if (!msgs || !msgs->isArray() || msgs->arr.empty())
    throw std::runtime_error("messages must be a non-empty array");
  for (const JsonValue &item : msgs->arr) {
    if (!item.isObject()) throw std::runtime_error("each message must be an object");
    const JsonValue *role = item.get("role");
    if (!role || !role->isString() || role->str.empty())
      throw std::runtime_error("each message must have a string role");
    ChatMessage msg;
    msg.role = role->str;
    if (const JsonValue *c = item.get("content")) msg.content = extractContent(*c);
    if (const JsonValue *rc = item.get("reasoning_content"); rc && rc->isString()) msg.reasoningContent = rc->str;
    req.messages.push_back(std::move(msg));
  }

  auto parseMaxTok = [&](const char *key) {
    if (const JsonValue *v = root.get(key); v && !v->isNull()) {
      if (!v->isNumber() || !v->isInt || v->i64 < 0 || v->i64 > 1000000)
        throw std::runtime_error(std::string(key) + " must be a non-negative integer");
      req.maxTokens = uint32_t(v->i64);
    }
  };
  parseMaxTok("max_tokens");
  parseMaxTok("max_completion_tokens");

  if (const JsonValue *v = root.get("temperature"); v && !v->isNull()) {
    if (!v->isNumber()) throw std::runtime_error("temperature must be a number");
    req.sampling.temperature = float(v->num);
  }
  if (const JsonValue *v = root.get("top_k"); v && !v->isNull()) {
    if (!v->isNumber() || !v->isInt || v->i64 < 0) throw std::runtime_error("top_k must be a non-negative integer");
    req.sampling.topK = uint32_t(v->i64);
  }
  if (const JsonValue *v = root.get("top_p"); v && !v->isNull()) {
    if (!v->isNumber()) throw std::runtime_error("top_p must be a number");
    req.sampling.topP = float(v->num);
  }
  if (const JsonValue *v = root.get("min_p"); v && !v->isNull()) {
    if (!v->isNumber()) throw std::runtime_error("min_p must be a number");
    req.sampling.minP = float(v->num);
  }
  if (const JsonValue *v = root.get("seed"); v && !v->isNull()) {
    if (!v->isNumber() || !v->isInt) throw std::runtime_error("seed must be an integer");
    req.sampling.seed = uint64_t(v->i64);
    req.hasSeed = true;
  }
  if (const JsonValue *v = root.get("stream"); v && !v->isNull()) {
    if (!v->isBool()) throw std::runtime_error("stream must be a boolean");
    req.stream = v->b;
  }
  if (const JsonValue *v = root.get("stop"); v && !v->isNull()) {
    if (v->isString()) {
      if (!v->str.empty()) req.stop.push_back(v->str);
    } else if (v->isArray()) {
      for (const JsonValue &s : v->arr) {
        if (!s.isString()) throw std::runtime_error("stop entries must be strings");
        if (!s.str.empty()) req.stop.push_back(s.str);
      }
    } else {
      throw std::runtime_error("stop must be a string or array of strings");
    }
  }

  // Thinking / reasoning effort: defaults to "off" (matching q4e spec / chatTokens).
  bool explicitEffort = false;
  if (const JsonValue *v = root.get("reasoning_effort"); v && !v->isNull()) {
    if (!v->isString()) throw std::runtime_error("reasoning_effort must be a string");
    req.reasoningEffort = normalizeEffort(v->str);
    explicitEffort = true;
  }
  if (const JsonValue *ctk = root.get("chat_template_kwargs"); ctk && !ctk->isNull()) {
    if (!ctk->isObject()) throw std::runtime_error("chat_template_kwargs must be an object");
    if (const JsonValue *et = ctk->get("enable_thinking"); et && !et->isNull()) {
      if (!et->isBool()) throw std::runtime_error("chat_template_kwargs.enable_thinking must be a boolean");
      if (!et->b) req.reasoningEffort = "off";
      else if (!explicitEffort) req.reasoningEffort = "high";
    }
    if (const JsonValue *re = ctk->get("reasoning_effort"); re && !re->isNull()) {
      if (!re->isString()) throw std::runtime_error("chat_template_kwargs.reasoning_effort must be a string");
      req.reasoningEffort = normalizeEffort(re->str);
    }
  }

  req.sampling.validate();
  return req;
}

// Formats messages with the Qwen4 chat template (docs/spec/reference_setup.md §2.3).
// For a single user message with reasoning_effort="off", this produces the exact
// string of chatTokens(tok, text) in src/tokenizer.cpp.
std::string formatChatPrompt(const ChatRequest &req) {
  std::string out;
  out += "<|im_start|>system\nReasoning effort is set to " + req.reasoningEffort + ".<|im_end|>\n";
  for (const ChatMessage &m : req.messages) {
    if (m.role == "system" || m.role == "developer") {
      out += "<|im_start|>system\n" + m.content + "<|im_end|>\n";
    } else if (m.role == "user") {
      out += "<|im_start|>user\n" + m.content + "<|im_end|>\n";
    } else if (m.role == "assistant") {
      out += "<|im_start|>assistant\n";
      if (!m.reasoningContent.empty()) {
        out += "<think>" + m.reasoningContent + "</think>" + m.content;
      } else if (m.content.rfind("<think>", 0) == 0) {
        out += m.content;
      } else {
        out += "<think></think>" + m.content;
      }
      out += "<|im_end|>\n";
    } else {
      throw std::runtime_error("unsupported message role: " + m.role);
    }
  }
  out += "<|im_start|>assistant\n";
  if (req.reasoningEffort == "off") out += "<think></think>";
  else out += "<think>";
  return out;
}

std::string deriveModelId(const std::string &path) {
  std::string name = path;
  const size_t slash = name.rfind('/');
  if (slash != std::string::npos) name = name.substr(slash + 1);
  if (name.size() > 5 && name.substr(name.size() - 5) == ".gguf") name.resize(name.size() - 5);
  // Strip split suffix like -00001-of-00002.
  const size_t ofPos = name.rfind("-of-");
  if (ofPos != std::string::npos && ofPos >= 6) {
    const size_t dash = name.rfind('-', ofPos - 1);
    if (dash != std::string::npos) {
      bool allDigits = true;
      for (size_t i = dash + 1; i < ofPos; ++i) allDigits &= std::isdigit(static_cast<unsigned char>(name[i])) != 0;
      for (size_t i = ofPos + 4; i < name.size(); ++i)
        allDigits &= std::isdigit(static_cast<unsigned char>(name[i])) != 0;
      if (allDigits) name.resize(dash);
    }
  }
  return name.empty() ? std::string("qwen4") : name;
}

// ------------------------------------------------------------------ Server state

struct StopEarly {};

const std::string kThinkEnd = "</think>"; // the model's token between its reasoning and its answer

struct ServerState {
  ServerOptions opts;
  std::string modelId;
  int64_t createdAt = 0;

  std::atomic<bool> ready{false};
  std::atomic<bool> loadFailed{false};
  std::string loadError;

  std::mutex inferMutex;
  std::unique_ptr<Engine> engine;
  std::unique_ptr<Safetensors> draftWeights;
  std::unique_ptr<DraftModel> draft;
  std::unique_ptr<Speculator> speculator;
  std::unique_ptr<Tokenizer> tokenizer;
  bool liveValid = false; // true when engine & draft hold a clean end-of-turn state
  Engine::Snapshot promptSnap;
  DraftModel::Snapshot draftPromptSnap;

  std::atomic<uint64_t> reqCounter{0};

  std::mutex connMutex;
  std::condition_variable connCv;
  int activeConns = 0;
};

void drainGpuQueue(Engine &engine) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [engine.gpu().queue() commandBuffer];
    [cb commit];
    [cb waitUntilCompleted];
  }
}

std::string makeRequestId(uint64_t seq) {
  char buf[48];
  std::snprintf(buf, sizeof buf, "chatcmpl-%08llx-%06llx",
                static_cast<unsigned long long>(std::time(nullptr)),
                static_cast<unsigned long long>(seq));
  return buf;
}

std::string buildUsageAndTimings(uint32_t promptTokens, uint32_t cachedTokens, uint32_t completionTokens,
                                 uint32_t firstEmission, double ttftSec, double decodeSec, uint32_t cycles,
                                 uint32_t drafted, uint32_t accepted) {
  const uint32_t decodeTokens = completionTokens > firstEmission ? (completionTokens - firstEmission) : 0u;
  const double promptMs = ttftSec * 1e3;
  const double newPromptTokens = promptTokens > cachedTokens ? double(promptTokens - cachedTokens) : 0.0;
  const double promptPerSec = ttftSec > 0.0 ? newPromptTokens / ttftSec : 0.0;
  const double predictedMs = decodeSec * 1e3;
  const double predictedPerSec = (decodeSec > 0.0 && decodeTokens > 0) ? double(decodeTokens) / decodeSec : 0.0;
  const double acceptedPerCycle = cycles > 0 ? double(accepted) / double(cycles) : 0.0;

  std::ostringstream oss;
  oss << "\"usage\":{\"prompt_tokens\":" << promptTokens
      << ",\"completion_tokens\":" << completionTokens
      << ",\"total_tokens\":" << (promptTokens + completionTokens) << "},"
      << "\"timings\":{\"prompt_n\":" << (promptTokens > cachedTokens ? (promptTokens - cachedTokens) : 0u)
      << ",\"prompt_ms\":" << fmtDouble(promptMs, 3)
      << ",\"prompt_per_second\":" << fmtDouble(promptPerSec, 3)
      << ",\"predicted_n\":" << completionTokens
      << ",\"predicted_ms\":" << fmtDouble(predictedMs, 3)
      << ",\"predicted_per_second\":" << fmtDouble(predictedPerSec, 3)
      << ",\"ttft_ms\":" << fmtDouble(promptMs, 3)
      << ",\"cache_n\":" << cachedTokens
      << ",\"draft_n\":" << drafted
      << ",\"draft_n_accepted\":" << accepted
      << ",\"cycles\":" << cycles
      << ",\"accepted_per_cycle\":" << fmtDouble(acceptedPerCycle, 4) << "},"
      << "\"metrics\":{\"speculation\":{\"cycles\":" << cycles
      << ",\"drafted\":" << drafted
      << ",\"accepted\":" << accepted
      << ",\"accepted_per_cycle\":" << fmtDouble(acceptedPerCycle, 4) << "}}";
  return oss.str();
}

// Finds earliest occurrence of any stop string in `buf`. Returns npos if none match.
size_t findStopMatch(const std::string &buf, const std::vector<std::string> &stops) {
  size_t best = std::string::npos;
  for (const std::string &s : stops) {
    const size_t pos = buf.find(s);
    if (pos != std::string::npos && pos < best) best = pos;
  }
  return best;
}

void handleChatCompletions(ServerState &st, int fd, const HttpRequest &httpReq) {
  if (!st.ready.load(std::memory_order_acquire)) {
    sendError(fd, 503, "service_unavailable", "model is still loading");
    return;
  }

  ChatRequest req;
  try {
    req = parseChatRequest(httpReq.body, st.modelId);
  } catch (const std::exception &e) {
    sendError(fd, 400, "invalid_request_error", e.what());
    return;
  }

  std::string promptText;
  try {
    promptText = formatChatPrompt(req);
  } catch (const std::exception &e) {
    sendError(fd, 400, "invalid_request_error", e.what());
    return;
  }

  // Assign a fresh random seed if stochastic sampling was requested without an explicit seed.
  if (!req.sampling.isGreedy() && !req.hasSeed) {
    std::random_device rd;
    req.sampling.seed = (uint64_t(rd()) << 32) ^ uint64_t(rd());
  }

  const std::string reqId = makeRequestId(++st.reqCounter);
  const int64_t created = int64_t(std::time(nullptr));

  size_t maxStopLen = 0;
  for (const std::string &s : req.stop) maxStopLen = std::max(maxStopLen, s.size());

  @autoreleasepool {
    const std::vector<uint32_t> promptIds = st.tokenizer->encode(promptText);
    if (promptIds.empty()) {
      sendError(fd, 400, "invalid_request_error", "encoded prompt is empty");
      return;
    }
    if (promptIds.size() + Engine::kMaxRows > st.engine->maxContext()) {
      sendError(fd, 400, "invalid_request_error",
                "prompt length (" + std::to_string(promptIds.size()) + ") exceeds max_context (" +
                    std::to_string(st.engine->maxContext()) + ")");
      return;
    }
    const uint32_t maxAvail = st.engine->maxContext() - uint32_t(promptIds.size()) - Engine::kMaxRows;
    const uint32_t effectiveMax = std::min(req.maxTokens, maxAvail);

    bool thinking = req.reasoningEffort != "off"; // until the model closes its reasoning
    uint32_t thinkEnd = 0;
    if (thinking) {
      try {
        thinkEnd = st.tokenizer->id(kThinkEnd);
      } catch (const std::exception &e) {
        sendError(fd, 500, "internal_error", e.what());
        return;
      }
    }

    if (req.stream) {
      const std::string hdr =
          "HTTP/1.1 200 OK\r\n"
          "Content-Type: text/event-stream\r\n"
          "Cache-Control: no-cache\r\n" +
          gCorsHeader + "Connection: close\r\n\r\n";
      if (!sendAll(fd, hdr)) return;

      const std::string roleChunk =
          "data: {\"id\":" + jsonEscape(reqId) +
          ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
          ",\"model\":" + jsonEscape(req.model) +
          ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
      if (!sendAll(fd, roleChunk)) return;
    }

    // Other requests wait while this one holds the model, so nothing below waits for the
    // client until the lock is released.
    std::unique_lock<std::mutex> lock(st.inferMutex);
    if (clientGone(fd)) return;

    using Clock = std::chrono::steady_clock;
    const auto tStart = Clock::now();
    Clock::time_point tFirst{};
    bool gotFirst = false;

    std::string pending;
    std::string fullReasoning, fullContent;
    SendQueue unsent;
    uint32_t emittedTokens = 0;
    bool stoppedByUserStop = false;
    bool clientDisconnected = false;

    // Moves the first n bytes of `pending` into the reply. False once the client is gone.
    auto emitText = [&](size_t n) -> bool {
      if (!n) return true;
      const std::string text = pending.substr(0, n);
      pending.erase(0, n);
      if (!req.stream) {
        (thinking ? fullReasoning : fullContent) += text;
        return true;
      }
      unsent.append(
          "data: {\"id\":" + jsonEscape(reqId) +
          ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
          ",\"model\":" + jsonEscape(req.model) +
          ",\"choices\":[{\"index\":0,\"delta\":{" + (thinking ? "\"reasoning_content\":" : "\"content\":") +
          jsonEscape(text) + "},\"finish_reason\":null}]}\n\n");
      return unsent.sendReady(fd);
    };

    auto stopIfClientGone = [&] {
      if (!clientGone(fd)) return;
      clientDisconnected = true;
      throw StopEarly{};
    };

    auto emitToken = [&](uint32_t token) {
      stopIfClientGone();
      if (!gotFirst) {
        gotFirst = true;
        tFirst = Clock::now();
      }
      ++emittedTokens;
      pending += st.tokenizer->decode(token);

      if (const size_t matchPos = findStopMatch(pending, req.stop); matchPos != std::string::npos) {
        clientDisconnected = !emitText(matchPos);
        pending.clear();
        stoppedByUserStop = true;
        throw StopEarly{};
      }
      if (thinking && token == thinkEnd) {
        pending.resize(pending.size() - kThinkEnd.size());
        clientDisconnected = !emitText(pending.size());
        thinking = false;
      } else {
        // Hold back at most (maxStopLen - 1) bytes so a split stop sequence is never flushed.
        const size_t keep = maxStopLen > 1 ? (maxStopLen - 1) : 0;
        if (pending.size() > keep)
          clientDisconnected = !emitText(completeUtf8Prefix(pending.substr(0, pending.size() - keep)));
      }
      if (clientDisconnected) throw StopEarly{};
    };

    auto prefixMatches = [](const std::vector<uint32_t> &cached, const std::vector<uint32_t> &prompt) -> bool {
      return !cached.empty() && prompt.size() > cached.size() &&
             std::memcmp(cached.data(), prompt.data(), cached.size() * sizeof(uint32_t)) == 0;
    };
    uint32_t reuseTokens = 0;
    GenerationStats stats;
    bool threwEarly = false;
    try {
      if (st.liveValid && st.engine->position() == st.draft->contextLength() &&
          prefixMatches(st.engine->history(), promptIds)) {
        st.engine->flushPending();
        reuseTokens = st.engine->position();
      } else if (st.promptSnap.valid() && prefixMatches(st.promptSnap.tokens, promptIds)) {
        st.engine->restoreSnapshot(st.promptSnap);
        st.draft->restoreSnapshot(st.draftPromptSnap);
        reuseTokens = uint32_t(st.promptSnap.tokens.size());
      } else {
        st.promptSnap.clear();
        st.liveValid = false;
      }
      stats = st.speculator->generate(
          promptIds, effectiveMax, st.opts.policy, emitToken, req.sampling, reuseTokens, [&]() {
            st.engine->saveSnapshot(st.promptSnap);
            st.draft->saveSnapshot(st.draftPromptSnap);
          },
          stopIfClientGone);
    } catch (const StopEarly &) {
      threwEarly = true;
      // Ensure any async draft-ahead command buffer finishes before resetting buffers.
      drainGpuQueue(*st.engine);
      st.engine->reset();
      st.draft->reset();
      st.liveValid = false; // promptSnap stays: nothing after it was saved changed what it relies on
    } catch (const std::exception &e) {
      drainGpuQueue(*st.engine);
      st.engine->reset();
      st.draft->reset();
      st.promptSnap.clear();
      st.liveValid = false;
      lock.unlock();
      if (req.stream) {
        unsent.append("data: " + errorBody("internal_error", e.what()) + "\n\n");
        unsent.flush(fd);
      } else {
        sendError(fd, 500, "internal_error", e.what());
      }
      return;
    }

    if (!threwEarly) {
      st.liveValid = (st.engine->position() == st.draft->contextLength());
    }
    lock.unlock();

    if (clientDisconnected) return;

    // Flush any remaining buffered bytes (normal completion).
    if (!emitText(pending.size())) return;

    const auto tEnd = Clock::now();
    const uint32_t promptTokens = uint32_t(promptIds.size());
    uint32_t completionTokens = emittedTokens;
    uint32_t firstEmission = 1;
    double ttftSec = std::chrono::duration<double>((gotFirst ? tFirst : tEnd) - tStart).count();
    double decodeSec = gotFirst ? std::chrono::duration<double>(tEnd - tFirst).count() : 0.0;
    uint32_t cycles = 0, drafted = 0, accepted = 0;
    std::string finishReason = "length";

    if (!threwEarly) {
      completionTokens = stats.generated;
      firstEmission = stats.firstEmission;
      ttftSec = stats.ttft;
      decodeSec = stats.decode;
      cycles = stats.cycles;
      drafted = stats.drafted;
      accepted = stats.accepted;
      finishReason = stats.stopped ? "stop" : "length";
    } else if (stoppedByUserStop) {
      finishReason = "stop";
    }

    const uint32_t cachedTokens = threwEarly ? reuseTokens : stats.cachedTokens;
    const std::string statsJson = buildUsageAndTimings(promptTokens, cachedTokens, completionTokens, firstEmission,
                                                       ttftSec, decodeSec, cycles, drafted, accepted);

    if (req.stream) {
      unsent.append(
          "data: {\"id\":" + jsonEscape(reqId) +
          ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
          ",\"model\":" + jsonEscape(req.model) +
          ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":" + jsonEscape(finishReason) + "}]," +
          statsJson + "}\n\n" + "data: [DONE]\n\n");
      unsent.flush(fd);
      return;
    }

    const std::string reasoning =
        fullReasoning.empty() ? "" : ",\"reasoning_content\":" + jsonEscape(fullReasoning);
    const std::string resp =
        "{\"id\":" + jsonEscape(reqId) +
        ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
        ",\"model\":" + jsonEscape(req.model) +
        ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" + jsonEscape(fullContent) +
        reasoning + "},\"finish_reason\":" + jsonEscape(finishReason) + "}]," +
        statsJson + "}";
    sendJson(fd, 200, resp);
  }
}

void handleClient(ServerState &st, int fd) {
  struct timeval tv {};
  tv.tv_sec = kIoTimeoutSec;
  tv.tv_usec = 0;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);

  HttpRequest req;
  HttpError err{400, "invalid_request_error", "bad request"};
  if (!readHttpRequest(fd, req, err)) {
    if (const int flags = ::fcntl(fd, F_GETFL, 0); flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    sendError(fd, err.status, err.type, err.message);
    return;
  }

  if (const int flags = ::fcntl(fd, F_GETFL, 0); flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK); // for sendReady()

  // Browsers name the web page that sends a request. Any page can reach this port, so only the
  // one the user allowed is served.
  if (const auto it = req.headers.find("origin"); it != req.headers.end()) {
    const std::string &allowed = st.opts.corsOrigin;
    if (allowed != "*" && allowed != it->second) {
      sendError(fd, 403, "invalid_request_error",
                "web pages from " + it->second + " may not use this server; start it with --cors-origin to allow them");
      return;
    }
  }

  if (req.method == "OPTIONS") {
    const std::string cors =
        "HTTP/1.1 204 No Content\r\n" + gCorsHeader +
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n";
    sendAll(fd, cors);
    return;
  }

  if (req.path == "/health") {
    if (req.method != "GET") {
      sendError(fd, 405, "invalid_request_error", "method not allowed");
    } else {
      sendJson(fd, 200, "{\"status\":\"ok\"}");
    }
    return;
  }

  if (req.path == "/ready") {
    if (req.method != "GET") {
      sendError(fd, 405, "invalid_request_error", "method not allowed");
    } else if (st.ready.load(std::memory_order_acquire)) {
      sendJson(fd, 200, "{\"ready\":true}");
    } else {
      sendJson(fd, 503, "{\"ready\":false}");
    }
    return;
  }

  if (req.path == "/v1/models") {
    if (req.method != "GET") {
      sendError(fd, 405, "invalid_request_error", "method not allowed");
    } else if (!st.ready.load(std::memory_order_acquire)) {
      sendError(fd, 503, "service_unavailable", "model is still loading");
    } else {
      const std::string body =
          "{\"object\":\"list\",\"data\":[{\"id\":" + jsonEscape(st.modelId) +
          ",\"object\":\"model\",\"created\":" + std::to_string(st.createdAt) +
          ",\"owned_by\":\"gorilla-alloy\"}]}";
      sendJson(fd, 200, body);
    }
    return;
  }

  if (req.path == "/v1/chat/completions") {
    if (req.method != "POST") {
      sendError(fd, 405, "invalid_request_error", "method not allowed");
    } else {
      handleChatCompletions(st, fd, req);
    }
    return;
  }

  sendError(fd, 404, "invalid_request_error", "not found: " + req.path);
}

int bindListenSocket(const std::string &host, uint16_t port) {
  struct addrinfo hints {};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;
  const std::string portStr = std::to_string(port);
  struct addrinfo *res = nullptr;
  const int rc = ::getaddrinfo(host.empty() ? nullptr : host.c_str(), portStr.c_str(), &hints, &res);
  if (rc != 0) throw std::runtime_error(std::string("getaddrinfo failed: ") + ::gai_strerror(rc));

  int listenFd = -1;
  int lastErr = 0;
  for (struct addrinfo *p = res; p; p = p->ai_next) {
    const int fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
    if (fd < 0) {
      lastErr = errno;
      continue;
    }
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (::bind(fd, p->ai_addr, p->ai_addrlen) == 0 && ::listen(fd, 64) == 0) {
      listenFd = fd;
      break;
    }
    lastErr = errno;
    ::close(fd);
  }
  ::freeaddrinfo(res);
  if (listenFd < 0)
    throw std::runtime_error("cannot bind " + host + ":" + portStr + ": " + std::strerror(lastErr));
  return listenFd;
}

} // namespace

int runServer(const ServerOptions &options) {
  gStopRequested = 0;
  ::signal(SIGPIPE, SIG_IGN);
  struct sigaction sa {};
  sa.sa_handler = handleSignal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  ::sigaction(SIGINT, &sa, nullptr);
  ::sigaction(SIGTERM, &sa, nullptr);

  ServerState st;
  st.opts = options;
  gCorsHeader.clear();
  if (!options.corsOrigin.empty()) {
    gCorsHeader = "Access-Control-Allow-Origin: " + options.corsOrigin + "\r\n";
    if (options.corsOrigin != "*") gCorsHeader += "Vary: Origin\r\n";
  }
  st.modelId = deriveModelId(options.modelPath);
  st.createdAt = int64_t(std::time(nullptr));

  const int listenFd = bindListenSocket(options.host, options.port);
  std::fprintf(stderr, "gorilla-alloy serve: listening on http://%s:%u (loading model %s ...)\n",
               options.host.c_str(), unsigned(options.port), st.modelId.c_str());
  std::fflush(stderr);

  // Load model & draft in the background so /health returns 200 and /ready returns 503 during startup.
  std::thread loader([&]() {
    @autoreleasepool {
      try {
        const auto t0 = std::chrono::steady_clock::now();
        EngineOptions eo;
        eo.maxContext = options.maxContext;
        auto eng = std::make_unique<Engine>(options.modelPath, options.metallibPath, eo);
        auto dw = std::make_unique<Safetensors>(options.draftPath);
        auto dr = std::make_unique<DraftModel>(eng->gpu(), *dw, eng->model(), options.fourBitDraft);
        auto sp = std::make_unique<Speculator>(*eng, *dr);
        auto tok = std::make_unique<Tokenizer>(eng->model());
        sp->warmup(options.policy);
        {
          std::lock_guard<std::mutex> lock(st.inferMutex);
          st.engine = std::move(eng);
          st.draftWeights = std::move(dw);
          st.draft = std::move(dr);
          st.speculator = std::move(sp);
          st.tokenizer = std::move(tok);
        }
        st.ready.store(true, std::memory_order_release);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "gorilla-alloy serve: ready in %.2f s (model=%s, max_context=%u, rows=%u, lookup_rows=%u, four_bit_draft=%d)\n",
                     sec, st.modelId.c_str(), st.engine->maxContext(), options.policy.rows, options.policy.lookupRows,
                     options.fourBitDraft ? 1 : 0);
        std::fflush(stderr);
      } catch (const std::exception &e) {
        st.loadError = e.what();
        st.loadFailed.store(true, std::memory_order_release);
        std::fprintf(stderr, "gorilla-alloy serve: failed to load model: %s\n", e.what());
        std::fflush(stderr);
      }
    }
  });

  while (!gStopRequested && !st.loadFailed.load(std::memory_order_acquire)) {
    struct pollfd pfd {};
    pfd.fd = listenFd;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, 100);
    if (pr <= 0) continue;
    if (!(pfd.revents & POLLIN)) continue;

    struct sockaddr_storage addr {};
    socklen_t addrLen = sizeof addr;
    const int clientFd = ::accept(listenFd, reinterpret_cast<struct sockaddr *>(&addr), &addrLen);
    if (clientFd < 0) continue;

    {
      std::lock_guard<std::mutex> lock(st.connMutex);
      ++st.activeConns;
    }
    const auto finish = [&st, clientFd] {
      ::close(clientFd);
      std::lock_guard<std::mutex> lock(st.connMutex);
      if (--st.activeConns == 0) st.connCv.notify_all();
    };
    try {
      std::thread([&st, clientFd, finish] {
        try {
          handleClient(st, clientFd);
        } catch (const std::exception &e) {
          std::fprintf(stderr, "gorilla-alloy serve: a request failed: %s\n", e.what());
        }
        finish();
      }).detach();
    } catch (const std::system_error &) { // no thread to be had
      finish();
    }
  }

  ::close(listenFd);
  if (gStopRequested)
    std::fprintf(stderr, "gorilla-alloy serve: stopping after the requests in progress; signal again to stop now\n");
  if (loader.joinable()) loader.join();

  // Wait for any in-flight client handlers to finish cleanly before destroying Engine/DraftModel.
  {
    std::unique_lock<std::mutex> lock(st.connMutex);
    st.connCv.wait(lock, [&]() { return st.activeConns == 0; });
  }

  if (st.loadFailed.load(std::memory_order_acquire)) return 1;
  std::fprintf(stderr, "gorilla-alloy serve: shutdown complete\n");
  std::fflush(stderr);
  return 0;
}

} // namespace q4e
