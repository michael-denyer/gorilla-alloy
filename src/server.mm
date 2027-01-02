// POSIX-socket OpenAI-compatible HTTP/1.1 server for gorilla-alloy.
#include "server.hpp"

#include "chat.hpp"
#include "chat_reply.hpp"
#include "draft.hpp"
#include "engine.hpp"
#include "http.hpp"
#include "json.hpp"
#include "model_queue.hpp"
#include "safetensors.hpp"
#include "session.hpp"
#include "tokenizer.hpp"

#include <fcntl.h>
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
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace q4e {
namespace {

constexpr int kMaxActiveConns = 64;
constexpr int kMaxGenConns = 16;
constexpr size_t kMaxPromptBytes = 4 * 1024 * 1024;

volatile sig_atomic_t gStopRequested = 0;

// The first signal lets the requests in progress finish, the second one does not.
void handleSignal(int signal) {
  if (gStopRequested) ::_exit(128 + signal);
  gStopRequested = 1;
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

struct ServerState {
  ServerOptions opts;
  std::string boundHost; // the address that opts.host stands for
  std::string corsHeaders;
  std::string modelId;
  int64_t createdAt = 0;

  std::atomic<bool> ready{false};
  std::atomic<bool> loadFailed{false};

  ModelQueue modelQueue;
  std::unique_ptr<Safetensors> draftWeights;
  std::unique_ptr<Engine> engine;
  std::unique_ptr<DraftModel> draft;
  std::unique_ptr<Session> session;
  std::unique_ptr<Tokenizer> tokenizer;

  std::atomic<uint64_t> reqCounter{0};

  std::mutex connMutex;
  std::condition_variable connCv;
  int activeConns = 0;
  int activeGenConns = 0;
};

struct GenSlot {
  ServerState &st;
  bool held = false;

  bool tryAcquire() {
    std::lock_guard<std::mutex> lock(st.connMutex);
    if (st.activeGenConns >= kMaxGenConns) return false;
    ++st.activeGenConns;
    held = true;
    return true;
  }

  ~GenSlot() {
    if (held) {
      std::lock_guard<std::mutex> lock(st.connMutex);
      --st.activeGenConns;
    }
  }
};

std::string makeRequestId(uint64_t seq) {
  char buf[48];
  std::snprintf(buf, sizeof buf, "chatcmpl-%08llx-%06llx",
                static_cast<unsigned long long>(std::time(nullptr)),
                static_cast<unsigned long long>(seq));
  return buf;
}

void handleChatCompletions(ServerState &st, int fd, const HttpRequest &httpReq) {
  if (!st.ready.load(std::memory_order_acquire)) {
    sendError(fd, 503, "service_unavailable", "model is still loading", st.corsHeaders);
    return;
  }

  // Before the prompt is tokenized, which can take 70 times the memory of its text.
  GenSlot genSlot{st};
  if (!genSlot.tryAcquire()) {
    sendError(fd, 503, "service_unavailable", "too many concurrent generation requests", st.corsHeaders);
    return;
  }

  ChatRequest req;
  try {
    req = parseChatRequest(httpReq.body, st.modelId);
  } catch (const std::exception &e) {
    sendError(fd, 400, "invalid_request_error", e.what(), st.corsHeaders);
    return;
  }

  size_t totalMsgBytes = 0;
  for (const auto &m : req.messages) {
    totalMsgBytes += m.content.size() + m.reasoningContent.size();
    if (totalMsgBytes > kMaxPromptBytes) {
      sendError(fd, 413, "invalid_request_error", "prompt text exceeds maximum size", st.corsHeaders);
      return;
    }
  }

  std::vector<uint32_t> promptIds;
  try {
    promptIds = chatPrompt(*st.tokenizer, req);
  } catch (const std::exception &e) {
    sendError(fd, 400, "invalid_request_error", e.what(), st.corsHeaders);
    return;
  }

  // Assign a fresh random seed if stochastic sampling was requested without an explicit seed.
  if (!req.sampling.isGreedy() && !req.hasSeed) {
    std::random_device rd;
    req.sampling.seed = (uint64_t(rd()) << 32) ^ uint64_t(rd());
  }

  @autoreleasepool {
    if (promptIds.empty()) {
      sendError(fd, 400, "invalid_request_error", "encoded prompt is empty", st.corsHeaders);
      return;
    }
    if (promptIds.size() + Engine::kMaxRows > st.engine->maxContext()) {
      sendError(fd, 400, "invalid_request_error",
                "prompt length (" + std::to_string(promptIds.size()) + ") exceeds max_context (" +
                    std::to_string(st.engine->maxContext()) + ")",
                st.corsHeaders);
      return;
    }
    const uint32_t maxAvail = st.engine->maxContext() - uint32_t(promptIds.size()) - Engine::kMaxRows;
    const uint32_t effectiveMax = std::min(req.maxTokens, maxAvail);

    ChatReply reply(req, makeRequestId(++st.reqCounter), int64_t(std::time(nullptr)), st.corsHeaders);
    if (!sendAll(fd, reply.start())) return;

    // Other requests wait while this one holds the model, so nothing below waits for the
    // client until the turn is released. Poll briefly so dead queued clients drop their slot.
    ModelQueue::Turn turn(st.modelQueue);
    while (!turn.waitFor(std::chrono::milliseconds(50))) {
      if (clientGone(fd)) return;
      if (gStopRequested) {
        SendQueue errQ;
        errQ.append(reply.fail("server shutting down"));
        errQ.flush(fd);
        return;
      }
    }
    if (clientGone(fd)) return;
    if (gStopRequested) {
      SendQueue errQ;
      errQ.append(reply.fail("server shutting down"));
      errQ.flush(fd);
      return;
    }

    SendQueue unsent;
    bool clientDisconnected = false;

    // Both callbacks return whether to go on.
    auto clientStays = [&] {
      clientDisconnected = clientGone(fd);
      return !clientDisconnected;
    };

    auto emitToken = [&](uint32_t token) {
      if (!clientStays()) return false;
      if (const std::string bytes = reply.add(st.tokenizer->decode(token)); !bytes.empty()) {
        unsent.append(bytes);
        clientDisconnected = !unsent.sendReady(fd);
      }
      return !clientDisconnected && !reply.stopped();
    };

    GenerationStats stats;
    try {
      stats = st.session->generate(promptIds, effectiveMax, st.opts.policy, emitToken, req.sampling, clientStays);
    } catch (const std::exception &e) {
      turn.release();
      std::fprintf(stderr, "gorilla-alloy serve: generation error: %s\n", e.what());
      if (!clientDisconnected) {
        unsent.append(reply.fail("internal server error"));
        unsent.flush(fd);
      }
      return;
    }
    turn.release();

    if (clientDisconnected) return;
    unsent.append(reply.finish(stats));
    unsent.flush(fd);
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
    sendError(fd, err.status, err.type, err.message, st.corsHeaders);
    return;
  }

  if (const int flags = ::fcntl(fd, F_GETFL, 0); flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK); // for sendReady()

  // Reject unexpected Host headers (mitigates DNS rebinding on same-origin GET endpoints).
  const auto hostIt = req.headers.find("host");
  if (req.version == "HTTP/1.1" && hostIt == req.headers.end()) {
    sendError(fd, 400, "invalid_request_error", "missing Host header", st.corsHeaders);
    return;
  }
  if (hostIt != req.headers.end() && !isAllowedHost(hostIt->second, st.opts.host, st.opts.allowedHosts) &&
      !isAllowedHost(hostIt->second, st.boundHost, st.opts.allowedHosts)) {
    sendError(fd, 403, "invalid_request_error", "disallowed Host header", st.corsHeaders);
    return;
  }

  // Browsers name the web page that sends a request. Any page can reach this port, so only the
  // one the user allowed is served.
  if (const auto it = req.headers.find("origin"); it != req.headers.end()) {
    const std::string &allowed = st.opts.corsOrigin;
    if (allowed != "*" && (allowed.empty() || allowed != it->second)) {
      sendError(fd, 403, "invalid_request_error",
                "web pages from " + it->second + " may not use this server; start it with --cors-origin to allow them",
                st.corsHeaders);
      return;
    }
  }

  if (req.method == "OPTIONS") {
    const std::string cors =
        "HTTP/1.1 204 No Content\r\n" + st.corsHeaders +
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: *, Authorization\r\n" // * does not cover Authorization
        "Connection: close\r\n\r\n";
    sendAll(fd, cors);
    return;
  }

  if (req.path == "/health") {
    if (req.method != "GET") {
      sendError(fd, 405, "invalid_request_error", "method not allowed", st.corsHeaders);
    } else {
      sendJson(fd, 200, "{\"status\":\"ok\"}", st.corsHeaders);
    }
    return;
  }

  if (req.path == "/ready") {
    if (req.method != "GET") {
      sendError(fd, 405, "invalid_request_error", "method not allowed", st.corsHeaders);
    } else if (st.ready.load(std::memory_order_acquire)) {
      sendJson(fd, 200, "{\"ready\":true}", st.corsHeaders);
    } else {
      sendJson(fd, 503, "{\"ready\":false}", st.corsHeaders);
    }
    return;
  }

  if (req.path == "/v1/models") {
    if (req.method != "GET") {
      sendError(fd, 405, "invalid_request_error", "method not allowed", st.corsHeaders);
    } else if (!st.ready.load(std::memory_order_acquire)) {
      sendError(fd, 503, "service_unavailable", "model is still loading", st.corsHeaders);
    } else {
      const std::string body =
          "{\"object\":\"list\",\"data\":[{\"id\":" + jsonEscape(st.modelId) +
          ",\"object\":\"model\",\"created\":" + std::to_string(st.createdAt) +
          ",\"owned_by\":\"gorilla-alloy\"}]}";
      sendJson(fd, 200, body, st.corsHeaders);
    }
    return;
  }

  if (req.path == "/v1/chat/completions") {
    if (req.method != "POST") {
      sendError(fd, 405, "invalid_request_error", "method not allowed", st.corsHeaders);
    } else {
      handleChatCompletions(st, fd, req);
    }
    return;
  }

  sendError(fd, 404, "invalid_request_error", "not found: " + req.path, st.corsHeaders);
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
  st.corsHeaders = corsHeadersFor(options.corsOrigin);
  st.modelId = deriveModelId(options.modelPath);
  st.createdAt = int64_t(std::time(nullptr));

  const int listenFd = bindListenSocket(options.host, options.port);
  st.boundHost = boundHost(listenFd);
  if (!isLoopbackHost(st.boundHost))
    std::fprintf(stderr, "gorilla-alloy serve: WARNING: bound to non-loopback host %s without authentication or TLS\n",
                 options.host.c_str());
  std::fprintf(stderr, "gorilla-alloy serve: listening on http://%s:%u (loading model %s ...)\n",
               options.host.c_str(), unsigned(options.port), st.modelId.c_str());
  std::fflush(stderr);

  // Load model & draft in the background so /health returns 200 and /ready returns 503 during startup.
  std::thread loader([&]() {
    @autoreleasepool {
      try {
        const auto t0 = std::chrono::steady_clock::now();
        auto dw = std::make_unique<Safetensors>(options.draftPath);
        auto eng = std::make_unique<Engine>(options.modelPath, options.metallibPath, options.engine);
        auto dr = std::make_unique<DraftModel>(eng->gpu(), *dw, eng->model(), eng->embedding);
        auto se = std::make_unique<Session>(*eng, *dr);
        auto tok = std::make_unique<Tokenizer>(eng->model());
        se->warmup(options.policy);
        st.draftWeights = std::move(dw);
        st.engine = std::move(eng);
        st.draft = std::move(dr);
        st.session = std::move(se);
        st.tokenizer = std::move(tok);
        st.ready.store(true, std::memory_order_release);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "gorilla-alloy serve: ready in %.2f s (model=%s, max_context=%u, rows=%u, lookup_rows=%u)\n",
                     sec, st.modelId.c_str(), st.engine->maxContext(), options.policy.rows, options.policy.lookupRows);
        std::fflush(stderr);
      } catch (const std::exception &e) {
        st.loadFailed.store(true, std::memory_order_release);
        std::fprintf(stderr, "gorilla-alloy serve: failed to load model: %s\n", e.what());
        std::fflush(stderr);
      }
    }
  });

  bool pollFailed = false;
  while (!gStopRequested && !st.loadFailed.load(std::memory_order_acquire)) {
    struct pollfd pfd {};
    pfd.fd = listenFd;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, 100);
    if (pr < 0) {
      if (errno == EINTR) continue;
      if (errno == EAGAIN) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        continue;
      }
      std::fprintf(stderr, "gorilla-alloy serve: poll failed: %s\n", std::strerror(errno));
      pollFailed = true;
      break;
    }
    if (pr == 0 || !(pfd.revents & POLLIN)) continue;

    struct sockaddr_storage addr {};
    socklen_t addrLen = sizeof addr;
    const int clientFd = ::accept(listenFd, reinterpret_cast<struct sockaddr *>(&addr), &addrLen);
    if (clientFd < 0) continue;

    bool overLimit = false;
    {
      std::lock_guard<std::mutex> lock(st.connMutex);
      if (st.activeConns >= kMaxActiveConns) {
        overLimit = true;
      } else {
        ++st.activeConns;
      }
    }
    if (overLimit) {
      if (const int flags = ::fcntl(clientFd, F_GETFL, 0); flags >= 0) ::fcntl(clientFd, F_SETFL, flags | O_NONBLOCK);
      sendError(clientFd, 503, "service_unavailable", "too many concurrent connections", st.corsHeaders);
      ::close(clientFd);
      continue;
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

  if (pollFailed || st.loadFailed.load(std::memory_order_acquire)) return 1;
  std::fprintf(stderr, "gorilla-alloy serve: shutdown complete\n");
  std::fflush(stderr);
  return 0;
}

} // namespace q4e
