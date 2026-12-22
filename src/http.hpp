#pragma once

#include <cstdint>
#include <map>
#include <string>

namespace q4e {

constexpr int kIoTimeoutSec = 30; // without progress by the client; not applied while generating

extern std::string gCorsHeader; // of every reply; set before the first connection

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

// Throws if it cannot listen there.
int bindListenSocket(const std::string &host, uint16_t port);
// False with `err` set if the client does not send a whole request.
bool readHttpRequest(int fd, HttpRequest &req, HttpError &err);

// Sends all of it. Waits for a client that reads slowly, but gives up on one that has
// stopped: kIoTimeoutSec without progress.
bool sendAll(int fd, const std::string &s);

// Buffered stream output with a read offset, so a slow client does not cause O(N^2) shifts.
struct SendQueue {
  std::string buf;
  size_t off = 0;

  void append(const std::string &s) { buf += s; }
  const char *data() const { return buf.data() + off; }
  size_t size() const { return buf.size() - off; }

  // Sends what the socket takes now and leaves the rest buffered. False once the client is
  // gone, or so far behind that the rest passes the largest request's size.
  bool sendReady(int fd);
  bool flush(int fd) const;
};

// Whether the client has closed the connection. One that only ends its sending side, as `nc`
// does after piped input, looks the same.
bool clientGone(int fd);

void sendJson(int fd, int status, const std::string &body);
std::string errorBody(const std::string &type, const std::string &message);
void sendError(int fd, int status, const std::string &type, const std::string &message);

} // namespace q4e
