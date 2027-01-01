#include "chat.hpp"

#include "json.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <stdexcept>

namespace q4e {
namespace {

constexpr size_t kMaxModelBytes = 1024; // every chunk of a stream repeats the name
constexpr size_t kMaxStopStrings = 8;
constexpr size_t kMaxStopBytes = 256;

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
      const JsonValue *type = part.get("type");
      if (type && !type->isString()) throw std::runtime_error("message content part type must be a string");
      const std::string kind = type ? type->str : "text"; // a part has its text under the name of its type
      const JsonValue *text = part.get(kind);
      if ((kind != "text" && kind != "refusal") || !text || !text->isString())
        throw std::runtime_error("message content parts must be text");
      out += text->str;
    }
    return out;
  }
  throw std::runtime_error("message content must be a string or array of text parts");
}

} // namespace

ChatRequest parseChatRequest(const std::string &body, const std::string &defaultModel) {
  const JsonValue root = parseJson(body);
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
    if (const JsonValue *rc = item.get("reasoning_content"); rc && !rc->isNull()) {
      if (!rc->isString()) throw std::runtime_error("message reasoning_content must be a string");
      msg.reasoningContent = rc->str;
    }
    req.messages.push_back(std::move(msg));
  }

  auto parseMaxTok = [&](const char *key) {
    if (const JsonValue *v = root.get(key); v && !v->isNull()) {
      if (!v->isNumber() || !v->isInt || v->i64 < 0 || v->i64 > 1000000)
        throw std::runtime_error(std::string(key) + " must be an integer from 0 to 1000000");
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
    req.sampling.topK = uint32_t(std::min<int64_t>(v->i64, UINT32_MAX));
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
    auto addStop = [&](const std::string &s) {
      if (s.empty()) return;
      if (s.size() > kMaxStopBytes) throw std::runtime_error("stop string is too long");
      if (req.stop.size() >= kMaxStopStrings) throw std::runtime_error("too many stop strings");
      req.stop.push_back(s);
    };
    if (v->isString()) {
      addStop(v->str);
    } else if (v->isArray()) {
      for (const JsonValue &s : v->arr) {
        if (!s.isString()) throw std::runtime_error("stop entries must be strings");
        addStop(s.str);
      }
    } else {
      throw std::runtime_error("stop must be a string or array of strings");
    }
  }

  // Thinking / reasoning effort: defaults to "off" (matching gorilla-alloy spec / chatTokens).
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

std::vector<uint32_t> chatPrompt(const Tokenizer &tok, const ChatRequest &req) {
  std::vector<uint32_t> out;
  appendTurn(tok, "system", "Reasoning effort is set to " + req.reasoningEffort + ".", out);
  for (const ChatMessage &m : req.messages) {
    if (m.role == "system" || m.role == "developer") {
      appendTurn(tok, "system", m.content, out);
    } else if (m.role == "user") {
      appendTurn(tok, "user", m.content, out);
    } else if (m.role == "assistant") {
      const bool hasThoughts = m.reasoningContent.empty() && m.content.rfind("<think>", 0) == 0 &&
                               m.content.find("</think>") != std::string::npos;
      appendTurn(tok, "assistant", (hasThoughts ? "" : "<think>" + m.reasoningContent + "</think>") + m.content, out);
    } else {
      throw std::runtime_error("unsupported message role: " + m.role);
    }
  }
  const std::string thoughts = req.reasoningEffort == "off" ? "<think></think>" : "<think>";
  const auto reply = tok.encode("<|im_start|>assistant\n" + thoughts);
  out.insert(out.end(), reply.begin(), reply.end());
  return out;
}

} // namespace q4e
