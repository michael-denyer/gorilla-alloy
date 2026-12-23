#pragma once

#include "sampling_cpu.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace q4e {

class Tokenizer;

struct ChatMessage {
  std::string role;
  std::string content;
  std::string reasoningContent;
};

struct ChatRequest {
  std::string model;
  std::vector<ChatMessage> messages;
  uint32_t maxTokens = 512;
  SamplingParams sampling;
  bool hasSeed = false;
  bool stream = false;
  std::vector<std::string> stop;
  std::string reasoningEffort = "off"; // off | low | high | xhigh
};

// Reads the body of a chat completion request. Throws on what it does not support.
ChatRequest parseChatRequest(const std::string &body, const std::string &defaultModel);
// The messages in the Qwen4 chat template (docs/spec/reference_setup.md §2.3).
// For a single user message with reasoning_effort="off", these are the tokens
// of chatTokens(tok, text) in src/tokenizer.cpp.
std::vector<uint32_t> chatPrompt(const Tokenizer &tok, const ChatRequest &req);

} // namespace q4e
