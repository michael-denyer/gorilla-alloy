#include "http.hpp"

#include "json.hpp"

#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace q4e {

bool isLoopbackHost(const std::string &host) {
  const std::string h = toLowerAscii(host);
  return h == "127.0.0.1" || h == "localhost" || h == "::1" || h == "[::1]";
}

std::string stripHostPort(const std::string &raw) {
  if (raw.empty()) return "";
  auto validPort = [](std::string_view p) {
    if (p.empty()) return true;
    if (p.size() > 5) return false;
    uint32_t v = 0;
    for (char c : p) {
      if (c < '0' || c > '9') return false;
      v = v * 10 + uint32_t(c - '0');
    }
    return v >= 1 && v <= 65535;
  };
  if (raw[0] == '[') {
    const size_t close = raw.find(']');
    if (close == std::string::npos) return "";
    if (close + 1 < raw.size()) {
      if (raw[close + 1] != ':' || !validPort(std::string_view(raw).substr(close + 2))) return "";
    }
    return toLowerAscii(raw.substr(1, close - 1));
  }
  const size_t colon = raw.find(':');
  if (colon != std::string::npos) {
    if (raw.find(':', colon + 1) != std::string::npos) return toLowerAscii(raw);
    if (!validPort(std::string_view(raw).substr(colon + 1))) return "";
    return toLowerAscii(raw.substr(0, colon));
  }
  return toLowerAscii(raw);
}

bool isAllowedHost(const std::string &hostHeader, const std::string &bindHost,
                   const std::vector<std::string> &allowedHosts) {
  const bool wildcard = bindHost.empty() || bindHost == "0.0.0.0" || bindHost == "::";
  if (wildcard && allowedHosts.empty()) return true;
  const std::string h = stripHostPort(hostHeader);
  if (h.empty()) return false;
  if (h == stripHostPort(bindHost)) return true;
  if ((wildcard || isLoopbackHost(bindHost)) &&
      (h == "127.0.0.1" || h == "localhost" || h == "localhost." || h == "::1"))
    return true;
  for (const std::string &entry : allowedHosts) {
    const std::string allowed = stripHostPort(entry);
    if (!allowed.empty() && h == allowed) return true;
  }
  return false;
}

std::string corsHeadersFor(const std::string &origin) {
  if (origin.empty()) return "";
  if (origin.find_first_of("\r\n") != std::string::npos) throw std::runtime_error("invalid --cors-origin");
  std::string h = "Access-Control-Allow-Origin: " + origin + "\r\n";
  if (origin != "*") h += "Vary: Origin\r\n";
  return h;
}

namespace {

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

std::string trimAscii(const std::string &s) {
  size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
  return s.substr(a, b - a);
}

// Takes digits only, where strtoull also takes spaces, a sign and 0x.
bool parseSize(const std::string &s, int base, uint64_t &n) {
  const char *end = s.data() + s.size();
  const auto r = std::from_chars(s.data(), end, n, base);
  return r.ec == std::errc() && r.ptr == end;
}

bool refuse(HttpError &err, int status, const char *message) {
  err = {status, "invalid_request_error", message};
  return false;
}

constexpr size_t kSlowestBody = 128 * 1024; // bytes a second

bool isTokenChar(unsigned char c) {
  if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
  switch (c) {
  case '!': case '#': case '$': case '%': case '&': case '\'': case '*': case '+':
  case '-': case '.': case '^': case '_': case '`': case '|': case '~':
    return true;
  default:
    return false;
  }
}

bool isValidToken(const std::string &s) {
  if (s.empty()) return false;
  for (unsigned char c : s)
    if (!isTokenChar(c)) return false;
  return true;
}

bool readSome(int fd, std::string &buf, std::chrono::steady_clock::time_point deadline) {
  char tmp[8192];
  for (;;) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return false;
    const auto remMs = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    const int waitMs = remMs <= 0 ? 1 : (remMs > 30000 ? 30000 : int(remMs));
    struct pollfd pfd {fd, POLLIN, 0};
    const int ready = ::poll(&pfd, 1, waitMs);
    if (ready < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (ready == 0) continue;
    const ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
    if (n > 0) {
      buf.append(tmp, size_t(n));
      return true;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && errno == EAGAIN) continue;
    return false;
  }
}

bool sendAll(int fd, const char *data, size_t len) {
  const int64_t deadlineSec = int64_t(kIoTimeoutSec) * 4 + int64_t(len / (16 * 1024));
  const auto hardDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(deadlineSec);
  size_t sent = 0;
  while (sent < len) {
    const ssize_t n = ::send(fd, data + sent, len - sent, 0);
    if (n > 0) {
      sent += size_t(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && errno == EAGAIN) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= hardDeadline) return false;
      const auto remMs = std::chrono::duration_cast<std::chrono::milliseconds>(hardDeadline - now).count();
      const int waitMs = int(std::min<int64_t>(kIoTimeoutSec * 1000, std::max<int64_t>(1, remMs)));
      struct pollfd pfd {fd, POLLOUT, 0};
      const int ready = ::poll(&pfd, 1, waitMs);
      if (ready > 0 || (ready < 0 && errno == EINTR)) continue;
    }
    return false;
  }
  return true;
}

} // namespace

bool sendAll(int fd, const std::string &s) { return sendAll(fd, s.data(), s.size()); }

bool parseHttpRequestHeader(const std::string &headerBlock, HttpRequest &req, HttpError &err) {
  req.headers.clear();
  req.query.clear();
  size_t lineEnd = headerBlock.find("\r\n");
  const std::string requestLine = headerBlock.substr(0, lineEnd);
  {
    const size_t sp1 = requestLine.find(' ');
    const size_t sp2 = sp1 == std::string::npos ? std::string::npos : requestLine.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos || requestLine.find(' ', sp2 + 1) != std::string::npos)
      return refuse(err, 400, "malformed HTTP request line");
    req.method = requestLine.substr(0, sp1);
    const std::string target = requestLine.substr(sp1 + 1, sp2 - sp1 - 1);
    req.version = requestLine.substr(sp2 + 1);
    if (!isValidToken(req.method) || target.empty() || (req.version != "HTTP/1.1" && req.version != "HTTP/1.0"))
      return refuse(err, 400, "malformed HTTP request line");
    const size_t q = target.find('?');
    if (q == std::string::npos) {
      req.path = target;
    } else {
      req.path = target.substr(0, q);
      req.query = target.substr(q + 1);
    }
  }
  if (lineEnd != std::string::npos) {
    size_t lineStart = lineEnd + 2;
    while (lineStart < headerBlock.size()) {
      lineEnd = headerBlock.find("\r\n", lineStart);
      const std::string line =
          lineEnd == std::string::npos ? headerBlock.substr(lineStart) : headerBlock.substr(lineStart, lineEnd - lineStart);
      const size_t colon = line.find(':');
      if (colon == std::string::npos) return refuse(err, 400, "malformed HTTP header line");
      const std::string rawName = line.substr(0, colon);
      if (!isValidToken(rawName)) return refuse(err, 400, "invalid HTTP header name");
      const std::string name = toLowerAscii(rawName), value = trimAscii(line.substr(colon + 1));
      if (name == "host" && req.headers.contains(name))
        return refuse(err, 400, "duplicate Host header");
      if (name == "content-length" && req.headers.contains(name) && req.headers[name] != value)
        return refuse(err, 400, "conflicting Content-Length headers");
      if (name == "transfer-encoding" && req.headers.contains(name))
        return refuse(err, 400, "duplicate Transfer-Encoding header");
      req.headers[name] = value;
      if (lineEnd == std::string::npos) break;
      lineStart = lineEnd + 2;
    }
  }
  if (req.headers.contains("transfer-encoding") && req.headers.contains("content-length"))
    return refuse(err, 400, "conflicting Transfer-Encoding and Content-Length headers");
  return true;
}

constexpr size_t kMaxChunkLine = 128;

bool decodeChunkedBody(std::string &raw, size_t pos, std::string &out, HttpError &err, const ReadMoreFn &readMore) {
  out.clear();
  if (pos > raw.size()) return refuse(err, 400, "unexpected EOF in chunked body");
  for (;;) {
    size_t crlf;
    while ((crlf = raw.find("\r\n", pos)) == std::string::npos && raw.size() - pos < kMaxChunkLine + 2) {
      if (!readMore || !readMore(raw)) return refuse(err, 400, "unexpected EOF in chunked body");
    }
    if (crlf == std::string::npos || crlf - pos > kMaxChunkLine) return refuse(err, 400, "malformed chunk header");
    std::string sizeLine = raw.substr(pos, crlf - pos);
    const size_t semi = sizeLine.find(';');
    if (semi != std::string::npos) sizeLine.resize(semi);
    sizeLine = trimAscii(sizeLine);
    uint64_t chunkSize = 0;
    if (!parseSize(sizeLine, 16, chunkSize)) return refuse(err, 400, "invalid chunk size");
    pos = crlf + 2;
    if (chunkSize == 0) {
      size_t trailerBytes = 0;
      for (;;) {
        size_t lineEnd;
        while ((lineEnd = raw.find("\r\n", pos)) == std::string::npos) {
          const size_t avail = raw.size() - pos;
          const bool couldBeFinalCrlf = avail == 0 || (avail == 1 && raw[pos] == '\r');
          if (!couldBeFinalCrlf && avail > kMaxHeaderBytes - trailerBytes)
            return refuse(err, 400, "chunked trailer exceeds maximum size");
          if (!readMore || !readMore(raw)) return refuse(err, 400, "unexpected EOF after final chunk");
        }
        const size_t lineLen = lineEnd - pos;
        if (lineLen > kMaxHeaderBytes - trailerBytes)
          return refuse(err, 400, "chunked trailer exceeds maximum size");
        pos = lineEnd + 2;
        if (lineLen == 0) return true;
        if (lineLen + 2 > kMaxHeaderBytes - trailerBytes)
          return refuse(err, 400, "chunked trailer exceeds maximum size");
        trailerBytes += lineLen + 2;
        if (pos >= kMaxHeaderBytes) {
          raw.erase(0, pos);
          pos = 0;
        }
      }
    }
    if (chunkSize > kMaxBodyBytes - out.size()) return refuse(err, 413, "request body exceeds maximum size");
    while (raw.size() - pos < size_t(chunkSize) + 2) {
      if (!readMore || !readMore(raw)) return refuse(err, 400, "unexpected EOF in chunk payload");
    }
    out.append(raw, pos, size_t(chunkSize));
    if (raw[pos + size_t(chunkSize)] != '\r' || raw[pos + size_t(chunkSize) + 1] != '\n')
      return refuse(err, 400, "missing CRLF after chunk payload");
    pos += size_t(chunkSize) + 2;
    // A one-byte chunk can bring 130 bytes of size line, so the bytes already read must not pile up.
    if (pos >= kMaxHeaderBytes) {
      raw.erase(0, pos);
      pos = 0;
    }
  }
}

bool SendQueue::sendReady(int fd) {
  return drainOnce([fd](const char *data, size_t len) -> std::ptrdiff_t {
    const ssize_t n = ::send(fd, data, len, 0);
    if (n < 0 && (errno == EAGAIN || errno == EINTR)) return 0;
    return std::ptrdiff_t(n);
  });
}

bool SendQueue::flush(int fd) const { return sendAll(fd, data(), size()); }

bool clientGone(int fd) {
  struct pollfd pfd {fd, POLLIN, 0}; // macOS reports POLLHUP only when POLLIN is asked for
  return ::poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLHUP | POLLERR)) != 0;
}

std::string jsonResponse(int status, const std::string &body, const std::string &extraHeaders) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << status << " " << statusText(status) << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << extraHeaders
      << "Connection: close\r\n\r\n"
      << body;
  return oss.str();
}

void sendJson(int fd, int status, const std::string &body, const std::string &extraHeaders) {
  sendAll(fd, jsonResponse(status, body, extraHeaders));
}

std::string errorBody(const std::string &type, const std::string &message) {
  return "{\"error\":{\"message\":" + jsonEscape(message) + ",\"type\":" + jsonEscape(type) + "}}";
}

void sendError(int fd, int status, const std::string &type, const std::string &message,
               const std::string &extraHeaders) {
  sendJson(fd, status, errorBody(type, message), extraHeaders);
}

bool readHttpRequest(int fd, HttpRequest &req, HttpError &err, int headerTimeoutSec) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(headerTimeoutSec);
  std::string raw;
  size_t headerEnd = std::string::npos;
  while ((headerEnd = raw.find("\r\n\r\n")) == std::string::npos) {
    if (raw.size() > kMaxHeaderBytes) return refuse(err, 400, "HTTP headers too large");
    if (!readSome(fd, raw, deadline)) return refuse(err, 400, "empty or truncated HTTP request");
  }
  if (headerEnd > kMaxHeaderBytes) return refuse(err, 400, "HTTP headers too large");
  const std::string headerBlock = raw.substr(0, headerEnd);
  if (!parseHttpRequestHeader(headerBlock, req, err)) return false;

  const size_t bodyStart = headerEnd + 4;
  bool chunked = false;
  if (auto it = req.headers.find("transfer-encoding"); it != req.headers.end()) {
    const std::string te = toLowerAscii(trimAscii(it->second));
    if (te != "chunked") return refuse(err, 400, "unsupported Transfer-Encoding");
    chunked = true;
  }
  if (chunked) {
    if (auto it = req.headers.find("expect"); it != req.headers.end() && toLowerAscii(it->second) == "100-continue") {
      if (!sendAll(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return refuse(err, 400, "client closed before request body");
    }
    // Its length is not known yet, so it gets the time of the largest body.
    const auto bodyDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(kMaxBodyBytes / kSlowestBody);
    return decodeChunkedBody(raw, bodyStart, req.body, err,
                             [fd, bodyDeadline](std::string &buf) { return readSome(fd, buf, bodyDeadline); });
  }

  size_t contentLength = 0;
  if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
    uint64_t n = 0;
    if (!parseSize(it->second, 10, n)) return refuse(err, 400, "invalid Content-Length");
    if (n > kMaxBodyBytes) return refuse(err, 413, "request body exceeds maximum size");
    contentLength = size_t(n);
  }
  if (auto it = req.headers.find("expect"); it != req.headers.end() && toLowerAscii(it->second) == "100-continue") {
    if (!sendAll(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return refuse(err, 400, "client closed before request body");
  }
  const int64_t bodySec = std::max<int64_t>(kIoTimeoutSec, int64_t(contentLength / kSlowestBody));
  const auto bodyDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(bodySec);
  if (raw.capacity() < bodyStart + contentLength) raw.reserve(bodyStart + contentLength);
  while (raw.size() < bodyStart + contentLength) {
    if (!readSome(fd, raw, bodyDeadline)) return refuse(err, 400, "unexpected EOF while reading request body");
  }
  raw.resize(bodyStart + contentLength);
  raw.erase(0, bodyStart);
  req.body = std::move(raw);
  return true;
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

std::string boundHost(int listenFd) {
  struct sockaddr_storage addr {};
  socklen_t len = sizeof addr;
  char host[NI_MAXHOST];
  auto *sa = reinterpret_cast<struct sockaddr *>(&addr);
  if (::getsockname(listenFd, sa, &len) != 0 ||
      ::getnameinfo(sa, len, host, sizeof host, nullptr, 0, NI_NUMERICHOST) != 0)
    throw std::runtime_error("cannot tell which address the server listens on");
  return host;
}

} // namespace q4e
