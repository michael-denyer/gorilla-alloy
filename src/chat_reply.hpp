#pragma once

#include "chat.hpp"
#include "generation_stats.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace q4e {

// What the client of a chat completion receives: the whole HTTP response, as bytes for the socket.
// A streamed reply comes out piece by piece, any other one complete at its end.
class ChatReply {
public:
  ChatReply(const ChatRequest &request, const std::string &id, int64_t created, std::string extraHeaders = "");

  // Each of these four returns the bytes to send next, if there are any.
  std::string start() const;
  // Takes the text of the model's next token. The token `</think>` ends the reasoning.
  std::string add(const std::string &token);
  std::string finish(const GenerationStats &stats);
  std::string fail(const std::string &message) const; // in place of finish(), after an error

  // A stop string has ended the reply, so no more tokens may be added.
  bool stopped() const { return stopped_; }

private:
  std::string take(size_t n);
  std::string chunk(const std::string &delta) const;

  bool stream_;
  std::vector<std::string> stop_;
  size_t held_ = 0;  // how many of the newest bytes may be the start of a stop string
  std::string head_; // the JSON of the reply, or of each of its chunks, up to the text
  std::string extraHeaders_;
  bool thinking_;    // until the model closes its reasoning
  bool stopped_ = false;
  std::string pending_;             // text that is not in the reply yet
  std::string reasoning_, content_; // the reply so far, unless it is streamed
};

} // namespace q4e
