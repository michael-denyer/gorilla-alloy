#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace q4e {

inline constexpr size_t kMaxHeaderBytes = 64 * 1024;
inline constexpr size_t kMaxBodyBytes = 16 * 1024 * 1024;
inline constexpr int kIoTimeoutSec = 30; // for the headers, and the least for a body or a send

// Host header validation helpers for loopback / explicit --allowed-host checks.
bool isLoopbackHost(const std::string &host);
std::string stripHostPort(const std::string &raw);
bool isAllowedHost(const std::string &hostHeader, const std::string &bindHost,
                   const std::vector<std::string> &allowedHosts = {});

// CORS response header lines (each ending in \r\n) for a configured allowed origin.
std::string corsHeadersFor(const std::string &origin);

struct HttpRequest {
  std::string method;
  std::string path;
  std::string query;
  std::string version;
  std::map<std::string, std::string> headers; // lowercased keys
  std::string body;
};

struct HttpError {
  int status = 0;
  std::string type;
  std::string message;
};

// Pulls more bytes into `raw`. Returns false on EOF or read failure.
using ReadMoreFn = std::function<bool(std::string &raw)>;

// Parses an HTTP request line and header lines (without the trailing \r\n\r\n).
bool parseHttpRequestHeader(const std::string &headerBlock, HttpRequest &req, HttpError &err);

// Decodes an HTTP/1.1 Transfer-Encoding: chunked body starting at `raw[pos]`.
// When `readMore` is empty, only the bytes already in `raw` are consulted.
bool decodeChunkedBody(std::string &raw, size_t pos, std::string &out, HttpError &err,
                       const ReadMoreFn &readMore = {});

// Throws if it cannot listen there.
int bindListenSocket(const std::string &host, uint16_t port);
// The address a socket listens on, as digits: "0.0.0.0" for --host 0. Throws if it has none.
std::string boundHost(int listenFd);
// False with `err` set if the client does not send a whole request.
bool readHttpRequest(int fd, HttpRequest &req, HttpError &err, int headerTimeoutSec = kIoTimeoutSec);

// Sends all of it. Allows kIoTimeoutSec * 4 plus 1 s per 16 KiB of payload (a 16 KiB/s floor).
bool sendAll(int fd, const std::string &s);

// Buffered stream output with a read offset, so a slow client does not cause O(N^2) shifts.
struct SendQueue {
  std::string buf;
  size_t off = 0;

  void append(const std::string &s) { buf += s; }
  void append(const char *data, size_t len) { buf.append(data, len); }
  const char *data() const { return buf.data() + off; }
  size_t size() const { return buf.size() - off; }
  bool empty() const { return off == buf.size(); }

  void compact() {
    if (off == buf.size()) {
      buf.clear();
      off = 0;
    } else if (off >= buf.size() / 2) {
      buf.erase(0, off);
      off = 0;
    }
  }

  void consume(size_t n) {
    if (n == 0) return;
    const size_t avail = size();
    off += n < avail ? n : avail;
    compact();
  }

  // Calls writer(data(), size()) -> bytes sent (>= 0), or < 0 on fatal error.
  // Returns false once writer fails or buffered bytes exceed maxBytes.
  template <typename Writer>
  bool drainOnce(Writer &&writer, size_t maxBytes = kMaxBodyBytes) {
    if (off < buf.size()) {
      const std::ptrdiff_t n = writer(data(), size());
      if (n > 0) consume(size_t(n));
      else if (n < 0) return false;
    }
    return size() <= maxBytes;
  }

  // Sends what the socket takes now and leaves the rest buffered. False once the client is
  // gone, or so far behind that the rest passes the largest request's size.
  bool sendReady(int fd);
  bool flush(int fd) const;
};

// Whether the client has closed the connection. One that only ends its sending side, as `nc`
// does after piped input, looks the same.
bool clientGone(int fd);

std::string jsonResponse(int status, const std::string &body, const std::string &extraHeaders = ""); // with its HTTP head
void sendJson(int fd, int status, const std::string &body, const std::string &extraHeaders = "");
std::string errorBody(const std::string &type, const std::string &message);
void sendError(int fd, int status, const std::string &type, const std::string &message,
               const std::string &extraHeaders = "");

} // namespace q4e
