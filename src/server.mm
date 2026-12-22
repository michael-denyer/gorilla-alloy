// POSIX-socket OpenAI-compatible HTTP/1.1 server for gorilla-alloy.
#include "server.hpp"

#include "chat.hpp"
#include "draft.hpp"
#include "engine.hpp"
#include "http.hpp"
#include "json.hpp"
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
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <ctime>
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

volatile sig_atomic_t gStopRequested = 0;

// The first signal lets the requests in progress finish, the second one does not.
void handleSignal(int signal) {
  if (gStopRequested) ::_exit(128 + signal);
  gStopRequested = 1;
}

std::string fmtDouble(double x, int digits = 3) {
  if (!std::isfinite(x)) return "0";
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.*f", digits, x);
  return buf;
}

const std::string kThinkEnd = "</think>"; // the model's token between its reasoning and its answer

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
  std::string modelId;
  int64_t createdAt = 0;

  std::atomic<bool> ready{false};
  std::atomic<bool> loadFailed{false};
  std::string loadError;

  std::mutex inferMutex;
  std::unique_ptr<Engine> engine;
  std::unique_ptr<Safetensors> draftWeights;
  std::unique_ptr<DraftModel> draft;
  std::unique_ptr<Session> session;
  std::unique_ptr<Tokenizer> tokenizer;

  std::atomic<uint64_t> reqCounter{0};

  std::mutex connMutex;
  std::condition_variable connCv;
  int activeConns = 0;
};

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

  std::vector<uint32_t> promptIds;
  try {
    promptIds = chatPrompt(*st.tokenizer, req);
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

    Session::Result result;
    try {
      result = st.session->generate(promptIds, effectiveMax, st.opts.policy, emitToken, req.sampling, stopIfClientGone);
    } catch (const std::exception &e) {
      lock.unlock();
      if (req.stream) {
        unsent.append("data: " + errorBody("internal_error", e.what()) + "\n\n");
        unsent.flush(fd);
      } else {
        sendError(fd, 500, "internal_error", e.what());
      }
      return;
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

    if (const auto &stats = result.stats) {
      completionTokens = stats->generated;
      firstEmission = stats->firstEmission;
      ttftSec = stats->ttft;
      decodeSec = stats->decode;
      cycles = stats->cycles;
      drafted = stats->drafted;
      accepted = stats->accepted;
      finishReason = stats->stopped ? "stop" : "length";
    } else if (stoppedByUserStop) {
      finishReason = "stop";
    }

    const std::string statsJson = buildUsageAndTimings(promptTokens, result.cachedTokens, completionTokens,
                                                       firstEmission, ttftSec, decodeSec, cycles, drafted, accepted);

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
        auto se = std::make_unique<Session>(*eng, *dr);
        auto tok = std::make_unique<Tokenizer>(eng->model());
        se->warmup(options.policy);
        {
          std::lock_guard<std::mutex> lock(st.inferMutex);
          st.engine = std::move(eng);
          st.draftWeights = std::move(dw);
          st.draft = std::move(dr);
          st.session = std::move(se);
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
