#include "http.hpp"

#include "json.hpp"

#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace q4e {

std::string gCorsHeader;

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

} // namespace

bool sendAll(int fd, const std::string &s) { return sendAll(fd, s.data(), s.size()); }

bool parseHttpRequestHeader(const std::string &headerBlock, HttpRequest &req, HttpError &err) {
  req.headers.clear();
  req.query.clear();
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
    size_t lineStart = lineEnd + 2;
    while (lineStart < headerBlock.size()) {
      lineEnd = headerBlock.find("\r\n", lineStart);
      const std::string line =
          lineEnd == std::string::npos ? headerBlock.substr(lineStart) : headerBlock.substr(lineStart, lineEnd - lineStart);
      const size_t colon = line.find(':');
      if (colon != std::string::npos) {
        const std::string name = toLowerAscii(trimAscii(line.substr(0, colon))), value = trimAscii(line.substr(colon + 1));
        if (name == "content-length" && req.headers.contains(name) && req.headers[name] != value) {
          err = {400, "invalid_request_error", "conflicting Content-Length headers"};
          return false;
        }
        req.headers[name] = value;
      }
      if (lineEnd == std::string::npos) break;
      lineStart = lineEnd + 2;
    }
  }
  return true;
}

constexpr size_t kMaxChunkLine = 128;

bool decodeChunkedBody(std::string &raw, size_t pos, std::string &out, HttpError &err, const ReadMoreFn &readMore) {
  out.clear();
  if (pos > raw.size()) {
    err = {400, "invalid_request_error", "unexpected EOF in chunked body"};
    return false;
  }
  for (;;) {
    size_t crlf;
    while ((crlf = raw.find("\r\n", pos)) == std::string::npos && raw.size() - pos < kMaxChunkLine + 2) {
      if (!readMore || !readMore(raw)) {
        err = {400, "invalid_request_error", "unexpected EOF in chunked body"};
        return false;
      }
    }
    if (crlf == std::string::npos || crlf - pos > kMaxChunkLine) {
      err = {400, "invalid_request_error", "malformed chunk header"};
      return false;
    }
    std::string sizeLine = raw.substr(pos, crlf - pos);
    const size_t semi = sizeLine.find(';');
    if (semi != std::string::npos) sizeLine.resize(semi);
    sizeLine = trimAscii(sizeLine);
    uint64_t chunkSize = 0;
    if (!parseSize(sizeLine, 16, chunkSize)) {
      err = {400, "invalid_request_error", "invalid chunk size"};
      return false;
    }
    pos = crlf + 2;
    if (chunkSize == 0) return true;
    if (chunkSize > kMaxBodyBytes - out.size()) {
      err = {413, "invalid_request_error", "request body exceeds maximum size"};
      return false;
    }
    while (raw.size() - pos < size_t(chunkSize) + 2) {
      if (!readMore || !readMore(raw)) {
        err = {400, "invalid_request_error", "unexpected EOF in chunk payload"};
        return false;
      }
    }
    out.append(raw, pos, size_t(chunkSize));
    if (raw[pos + size_t(chunkSize)] != '\r' || raw[pos + size_t(chunkSize) + 1] != '\n') {
      err = {400, "invalid_request_error", "missing CRLF after chunk payload"};
      return false;
    }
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

std::string jsonResponse(int status, const std::string &body) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << status << " " << statusText(status) << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << gCorsHeader
      << "Connection: close\r\n\r\n"
      << body;
  return oss.str();
}

void sendJson(int fd, int status, const std::string &body) { sendAll(fd, jsonResponse(status, body)); }

std::string errorBody(const std::string &type, const std::string &message) {
  return "{\"error\":{\"message\":" + jsonEscape(message) + ",\"type\":" + jsonEscape(type) + "}}";
}

void sendError(int fd, int status, const std::string &type, const std::string &message) {
  sendJson(fd, status, errorBody(type, message));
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
  if (!parseHttpRequestHeader(headerBlock, req, err)) return false;

  const size_t bodyStart = headerEnd + 4;
  bool chunked = false;
  if (auto it = req.headers.find("transfer-encoding"); it != req.headers.end()) {
    if (toLowerAscii(it->second).find("chunked") != std::string::npos) chunked = true;
  }
  if (chunked) {
    if (auto it = req.headers.find("expect"); it != req.headers.end() && toLowerAscii(it->second) == "100-continue") {
      sendAll(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    }
    return decodeChunkedBody(raw, bodyStart, req.body, err, [fd](std::string &buf) { return readSome(fd, buf); });
  }

  size_t contentLength = 0;
  if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
    uint64_t n = 0;
    if (!parseSize(it->second, 10, n)) {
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

} // namespace q4e
