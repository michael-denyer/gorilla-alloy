#include "chat_reply.hpp"

#include "http.hpp"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace q4e {
namespace {

const std::string kThinkEnd = "</think>"; // the model's token between its reasoning and its answer

std::string fmtDouble(double x, int digits = 3) {
  if (!std::isfinite(x)) return "0";
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.*f", digits, x);
  return buf;
}

std::string usageAndTimings(const GenerationStats &s) {
  const uint32_t newPromptTokens = s.promptTokens > s.cachedTokens ? s.promptTokens - s.cachedTokens : 0u;
  const uint32_t decodeTokens = s.generated > s.firstEmission ? s.generated - s.firstEmission : 0u;
  const double promptMs = s.ttft * 1e3;
  const double promptPerSec = s.ttft > 0.0 ? double(newPromptTokens) / s.ttft : 0.0;
  const double predictedPerSec = s.decode > 0.0 ? double(decodeTokens) / s.decode : 0.0;
  const double acceptedPerCycle = s.cycles > 0 ? double(s.accepted) / double(s.cycles) : 0.0;

  std::ostringstream oss;
  oss << "\"usage\":{\"prompt_tokens\":" << s.promptTokens
      << ",\"completion_tokens\":" << s.generated
      << ",\"total_tokens\":" << (s.promptTokens + s.generated) << "},"
      << "\"timings\":{\"prompt_n\":" << newPromptTokens
      << ",\"prompt_ms\":" << fmtDouble(promptMs)
      << ",\"prompt_per_second\":" << fmtDouble(promptPerSec)
      << ",\"predicted_n\":" << s.generated
      << ",\"predicted_ms\":" << fmtDouble(s.decode * 1e3)
      << ",\"predicted_per_second\":" << fmtDouble(predictedPerSec)
      << ",\"ttft_ms\":" << fmtDouble(promptMs)
      << ",\"cache_n\":" << s.cachedTokens
      << ",\"draft_n\":" << s.drafted
      << ",\"draft_n_accepted\":" << s.accepted
      << ",\"cycles\":" << s.cycles
      << ",\"accepted_per_cycle\":" << fmtDouble(acceptedPerCycle, 4) << "},"
      << "\"metrics\":{\"speculation\":{\"cycles\":" << s.cycles
      << ",\"drafted\":" << s.drafted
      << ",\"accepted\":" << s.accepted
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

} // namespace

ChatReply::ChatReply(const ChatRequest &request, const std::string &id, int64_t created, std::string extraHeaders)
    : stream_(request.stream), stop_(request.stop), extraHeaders_(std::move(extraHeaders)),
      thinking_(request.reasoningEffort != "off") {
  for (const std::string &s : stop_)
    if (!s.empty()) held_ = std::max(held_, s.size() - 1);
  head_ = "{\"id\":" + jsonEscape(id) +
          ",\"object\":" + (stream_ ? "\"chat.completion.chunk\"" : "\"chat.completion\"") +
          ",\"created\":" + std::to_string(created) +
          ",\"model\":" + jsonEscape(request.model) +
          ",\"choices\":[{\"index\":0,";
}

std::string ChatReply::chunk(const std::string &delta) const {
  return "data: " + head_ + "\"delta\":{" + delta + "},\"finish_reason\":null}]}\n\n";
}

std::string ChatReply::start() const {
  if (!stream_) return "";
  return "HTTP/1.1 200 OK\r\n"
         "Content-Type: text/event-stream\r\n"
         "Cache-Control: no-cache\r\n" +
         extraHeaders_ + "Connection: close\r\n\r\n" + chunk("\"role\":\"assistant\",\"content\":\"\"");
}

// Moves the first n pending bytes into the reply, and returns what a stream sends for them.
std::string ChatReply::take(size_t n) {
  std::string bytes;
  if (!n) return bytes;
  if (stream_) bytes = chunk((thinking_ ? "\"reasoning_content\":" : "\"content\":") + jsonEscape(pending_.substr(0, n)));
  else (thinking_ ? reasoning_ : content_).append(pending_, 0, n);
  pending_.erase(0, n);
  return bytes;
}

std::string ChatReply::add(const std::string &token) {
  pending_ += token;
  if (const size_t match = findStopMatch(pending_, stop_); match != std::string::npos) {
    stopped_ = true;
    pending_.resize(match);
    return take(match);
  }
  if (thinking_ && token == kThinkEnd) {
    pending_.resize(pending_.size() - kThinkEnd.size());
    std::string bytes = take(pending_.size());
    thinking_ = false;
    return bytes;
  }
  if (!stream_) return "";
  if (pending_.size() <= held_) return "";
  return take(completeUtf8Prefix(std::string_view(pending_.data(), pending_.size() - held_)));
}

std::string ChatReply::finish(const GenerationStats &stats) {
  const std::string last = take(pending_.size());
  const std::string rest = std::string("\"finish_reason\":") + (stats.stopped || stopped_ ? "\"stop\"" : "\"length\"") +
                           "}]," + usageAndTimings(stats) + "}";
  if (stream_) return last + "data: " + head_ + "\"delta\":{}," + rest + "\n\ndata: [DONE]\n\n";

  const std::string reasoning = reasoning_.empty() ? "" : ",\"reasoning_content\":" + jsonEscape(reasoning_);
  return jsonResponse(200,
                      head_ + "\"message\":{\"role\":\"assistant\",\"content\":" + jsonEscape(content_) + reasoning +
                          "}," + rest,
                      extraHeaders_);
}

std::string ChatReply::fail(const std::string &message) const {
  const std::string body = errorBody("internal_error", message);
  return stream_ ? "data: " + body + "\n\n" : jsonResponse(500, body, extraHeaders_);
}

} // namespace q4e
