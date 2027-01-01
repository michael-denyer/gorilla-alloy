#pragma once

#include "speculate.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace q4e {

struct ServerOptions {
  std::string host = "127.0.0.1";
  uint16_t port = 8123;
  std::string modelPath;
  std::string draftPath;
  std::string metallibPath;
  EngineOptions engine;
  TreePolicy policy;
  std::string corsOrigin; // the web page origin that may use the server, "*" for any, empty for none
  std::vector<std::string> allowedHosts; // extra Host header names allowed; on wildcard binds loopback stays allowed, list LAN IPs
};

// Runs a POSIX-socket OpenAI-compatible HTTP/1.1 server until SIGINT or SIGTERM.
// Binds and listens immediately so GET /health returns 200 and GET /ready returns
// 503 while the target model and draft are loading.
int runServer(const ServerOptions &options);

} // namespace q4e
