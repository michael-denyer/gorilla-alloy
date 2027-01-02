// Deterministic randomized property tests for src/json.hpp, src/http.hpp, src/chat.hpp and src/chat_reply.hpp (no model,
// no GPU).
#include "../src/chat.hpp"
#include "../src/chat_reply.hpp"
#include "../src/http.hpp"
#include "../src/json.hpp"
#include "../src/model_queue.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <future>
#include <optional>
#include <random>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int gFailures = 0;

void fail(const char *area, const std::string &msg) {
  if (++gFailures <= 20) std::fprintf(stderr, "FAIL [%s]: %s\n", area, msg.c_str());
}

void check(const char *area, bool cond, const std::string &msg) {
  if (!cond) fail(area, msg);
}

// The message of what `read` throws, or "".
template <class Read> std::string refusal(Read read) {
  try {
    read();
  } catch (const std::exception &e) {
    return e.what();
  }
  return "";
}

bool isStrictUtf8(const std::string &s) {
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80) {
      ++i;
      continue;
    }
    if (b0 >= 0xC2 && b0 <= 0xDF) {
      if (i + 1 >= s.size()) return false;
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      if ((b1 & 0xC0) != 0x80) return false;
      i += 2;
      continue;
    }
    if (b0 >= 0xE0 && b0 <= 0xEF) {
      if (i + 2 >= s.size()) return false;
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
      const unsigned char lo = b0 == 0xE0 ? 0xA0 : 0x80;
      const unsigned char hi = b0 == 0xED ? 0x9F : 0xBF;
      if (b1 < lo || b1 > hi || (b2 & 0xC0) != 0x80) return false;
      i += 3;
      continue;
    }
    if (b0 >= 0xF0 && b0 <= 0xF4) {
      if (i + 3 >= s.size()) return false;
      const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
      const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
      const unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
      const unsigned char lo = b0 == 0xF0 ? 0x90 : 0x80;
      const unsigned char hi = b0 == 0xF4 ? 0x8F : 0xBF;
      if (b1 < lo || b1 > hi || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return false;
      i += 4;
      continue;
    }
    return false;
  }
  return true;
}

void appendCodepointUtf8(uint32_t cp, std::string &out) {
  if (cp < 0x80) {
    out += char(cp);
  } else if (cp < 0x800) {
    out += char(0xC0 | (cp >> 6));
    out += char(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += char(0xE0 | (cp >> 12));
    out += char(0x80 | ((cp >> 6) & 0x3F));
    out += char(0x80 | (cp & 0x3F));
  } else {
    out += char(0xF0 | (cp >> 18));
    out += char(0x80 | ((cp >> 12) & 0x3F));
    out += char(0x80 | ((cp >> 6) & 0x3F));
    out += char(0x80 | (cp & 0x3F));
  }
}

std::string randomAdversarialBytes(std::mt19937_64 &rng, size_t maxLen) {
  static constexpr unsigned char kInteresting[] = {
      0x00, 0x08, 0x09, 0x0A, 0x0C, 0x0D, 0x1F, 0x20, '"', '\\', '/', 'a', 0x7F,
      0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC1, 0xC2, 0xC3, 0xDF,
      0xE0, 0xE6, 0xED, 0xEE, 0xEF, 0xF0, 0xF4, 0xF5, 0xF8, 0xFE, 0xFF,
  };
  const size_t n = size_t(rng() % (maxLen + 1));
  std::string s;
  s.reserve(n);
  const bool biased = (rng() & 1) != 0;
  for (size_t i = 0; i < n; ++i) {
    if (biased) s += char(kInteresting[rng() % sizeof(kInteresting)]);
    else s += char(rng() & 0xFF);
  }
  return s;
}

std::string randomValidUtf8(std::mt19937_64 &rng, size_t maxCodepoints) {
  const size_t n = size_t(rng() % (maxCodepoints + 1));
  std::string s;
  for (size_t i = 0; i < n; ++i) {
    const uint64_t bucket = rng() % 5;
    uint32_t cp = 0;
    if (bucket == 0) cp = uint32_t(rng() % 0x80);
    else if (bucket == 1) cp = uint32_t(0x80 + rng() % (0x800 - 0x80));
    else if (bucket == 2) cp = uint32_t(0x800 + rng() % (0xD800 - 0x800));
    else if (bucket == 3) cp = uint32_t(0xE000 + rng() % (0x10000 - 0xE000));
    else cp = uint32_t(0x10000 + rng() % (0x110000 - 0x10000));
    appendCodepointUtf8(cp, s);
  }
  return s;
}

void testUtf8AndJsonEscape(std::mt19937_64 &rng) {
  const std::vector<std::string> fixed = {
      "",
      "hello",
      std::string("\x7f\x80\xdf\xbf\xe0\xa0\x80\xed\x9f\xbf\xee\x80\x80\xef\xbf\xbf", 16),
      std::string("\xf0\x90\x80\x80\xf4\x8f\xbf\xbf", 8),
      std::string("\x00\x01\x08\x09\x0a\x0c\x0d\x1f\"\\/", 11),
      std::string("\xc0\xaf", 2),
      std::string("\xc1\xbf", 2),
      std::string("\xc3", 1),
      std::string("\xe0\x80\x80", 3),
      std::string("\xe6\x97", 2),
      std::string("\xed\xa0\x80", 3),
      std::string("\xed\xbf\xbf", 3),
      std::string("\xf0\x80\x80\x80", 4),
      std::string("\xf0\x9f\x9a", 3),
      std::string("\xf4\x90\x80\x80", 4),
      std::string("\xf5\x80\x80\x80", 4),
      std::string("\x80", 1),
      std::string("\xbf", 1),
      std::string("\xf8\x88\x80\x80\x80", 5),
      std::string("\xff", 1),
  };

  auto verify = [](const std::string &s) {
    const std::string clean = q4e::validUtf8(s);
    if (!isStrictUtf8(clean)) {
      fail("validUtf8", "output is not valid UTF-8");
      return;
    }
    if (q4e::validUtf8(clean) != clean) {
      fail("validUtf8", "not idempotent");
      return;
    }
    const std::string escaped = q4e::jsonEscape(s);
    try {
      const q4e::JsonValue parsed = q4e::parseJson(escaped);
      if (!parsed.isString() || parsed.str != clean) {
        fail("jsonEscape", "round-trip mismatch");
      }
    } catch (const std::exception &e) {
      fail("jsonEscape", std::string("parseJson threw: ") + e.what());
    }
  };

  for (const auto &s : fixed) verify(s);
  for (int b = 0; b < 256; ++b) verify(std::string(1, char(b)));
  for (int i = 0; i < 10000; ++i) verify(randomAdversarialBytes(rng, 48));

  // Verify parseJson nesting limit and surrogate pair decoding.
  {
    const std::string okNest = std::string(q4e::kMaxJsonDepth, '[') + "0" + std::string(q4e::kMaxJsonDepth, ']');
    try {
      (void)q4e::parseJson(okNest);
    } catch (const std::exception &e) {
      fail("parseJson", std::string("kMaxJsonDepth rejected: ") + e.what());
    }
    const std::string tooDeep = std::string(q4e::kMaxJsonDepth + 1, '[') + "0" + std::string(q4e::kMaxJsonDepth + 1, ']');
    bool threw = false;
    try {
      (void)q4e::parseJson(tooDeep);
    } catch (const std::exception &) {
      threw = true;
    }
    check("parseJson", threw, "kMaxJsonDepth + 1 must be rejected");
  }
  {
    const q4e::JsonValue v = q4e::parseJson("\"\\uD83D\\uDE80\"");
    check("parseJson", v.isString() && v.str == "\xF0\x9F\x9A\x80", "surrogate pair decode");
  }
  for (const char *half : {"\"\\uD83D\"", "\"\\uDE80\""})
    check("parseJson", refusal([&] { (void)q4e::parseJson(half); }).starts_with("unpaired "), half);
}

void testCompleteUtf8Prefix(std::mt19937_64 &rng) {
  check("completeUtf8Prefix", q4e::completeUtf8Prefix("") == 0, "empty string");
  check("completeUtf8Prefix", q4e::completeUtf8Prefix(std::string("\xF8", 1)) == 1, "invalid lead does not stall");
  check("completeUtf8Prefix", q4e::completeUtf8Prefix(std::string(5, char(0x80))) == 5, "continuation run does not stall");

  for (int trial = 0; trial < 1000; ++trial) {
    const std::string s = randomValidUtf8(rng, 24);
    for (size_t cut = 0; cut <= s.size(); ++cut) {
      const std::string pref = s.substr(0, cut);
      const size_t p = q4e::completeUtf8Prefix(pref);
      if (p > cut) {
        fail("completeUtf8Prefix", "prefix exceeds cut");
        return;
      }
      if (!isStrictUtf8(s.substr(0, p)) || !isStrictUtf8(s.substr(p))) {
        fail("completeUtf8Prefix", "split broke a valid UTF-8 codepoint");
        return;
      }
    }
    // Streaming invariant: emit completeUtf8Prefix after random chunks, reassemble exact string.
    std::string pending, emitted;
    size_t pos = 0;
    while (pos < s.size()) {
      const size_t step = 1 + size_t(rng() % 5);
      const size_t take = std::min(step, s.size() - pos);
      pending.append(s, pos, take);
      pos += take;
      const size_t emitLen = q4e::completeUtf8Prefix(pending);
      if (emitLen > pending.size()) {
        fail("completeUtf8Prefix", "emitLen > pending.size()");
        return;
      }
      const std::string chunk = pending.substr(0, emitLen);
      if (!isStrictUtf8(chunk)) {
        fail("completeUtf8Prefix", "emitted chunk is not valid UTF-8");
        return;
      }
      emitted += chunk;
      pending.erase(0, emitLen);
    }
    if (!pending.empty() || emitted != s) {
      fail("completeUtf8Prefix", "streaming reassembly mismatch");
      return;
    }
  }

  for (int i = 0; i < 2000; ++i) {
    const std::string s = randomAdversarialBytes(rng, 32);
    if (q4e::completeUtf8Prefix(s) > s.size()) {
      fail("completeUtf8Prefix", "exceeded size on adversarial bytes");
      return;
    }
  }
}

void testChunkedDecoder(std::mt19937_64 &rng) {
  auto expectOk = [](const char *label, const std::string &wire, const std::string &want) {
    std::string raw = wire;
    std::string out;
    q4e::HttpError err{};
    const bool ok = q4e::decodeChunkedBody(raw, 0, out, err);
    check(label, ok && out == want, ok ? "decoded mismatch" : err.message);
  };
  // The message tells which check refused the body, because most of them answer 400.
  auto expectErr = [](const char *label, const std::string &wire, int wantStatus, const std::string &wantMessage) {
    std::string raw = wire;
    std::string out;
    q4e::HttpError err{};
    const bool ok = q4e::decodeChunkedBody(raw, 0, out, err);
    check(label, !ok && err.status == wantStatus && err.message == wantMessage,
          ok ? "unexpected success" : std::to_string(err.status) + " " + err.message);
  };

  expectOk("chunked:empty", "0\r\n\r\n", "");
  expectErr("chunked:empty-short", "0\r\n", 400, "unexpected EOF after final chunk");
  expectOk("chunked:trailer", "5\r\nhello\r\n0\r\nX-Sum: abc\r\nX-Other: 1\r\n\r\n", "hello");
  expectOk("chunked:trailer-only", "0\r\nX-Sum: abc\r\n\r\n", "");
  expectErr("chunked:trailer-too-large", "0\r\n" + std::string(q4e::kMaxHeaderBytes + 1, 'a') + "\r\n\r\n", 400,
            "chunked trailer exceeds maximum size");
  expectErr("chunked:trailer-unterminated", "0\r\nX-Sum: abc\r\n", 400, "unexpected EOF after final chunk");
  // Chunked trailer fed byte-by-byte, cumulative cap, and exact-cap split final CRLF.
  {
    const std::string wire = "5\r\nhello\r\n0\r\nX-Sum: abc\r\nX-More: def\r\n\r\n";
    size_t idx = 0;
    auto readOne = [&](std::string &buf) {
      if (idx >= wire.size()) return false;
      buf += wire[idx++];
      return true;
    };
    std::string raw, out;
    q4e::HttpError err{};
    check("chunked:trailer-trickle", q4e::decodeChunkedBody(raw, 0, out, err, readOne) && out == "hello", err.message);
  }
  {
    // Cumulative trailer size crossing kMaxHeaderBytes across many short lines (also triggers mid-trailer erase).
    const std::string line = "X-T: " + std::string(100, 'a') + "\r\n"; // 107 bytes
    const size_t nLines = q4e::kMaxHeaderBytes / line.size() + 1;
    size_t sent = 0;
    auto readLines = [&](std::string &buf) {
      if (sent++ < nLines) {
        buf += line;
        return true;
      }
      buf += "\r\n";
      return true;
    };
    std::string raw = "0\r\n", out;
    q4e::HttpError err{};
    check("chunked:trailer-cumulative-cap",
          !q4e::decodeChunkedBody(raw, 0, out, err, readLines) && err.status == 400 &&
              err.message == "chunked trailer exceeds maximum size",
          err.message);
  }
  {
    // Exact kMaxHeaderBytes trailer passes even when the terminating CRLF arrives split across reads.
    const std::string exactLine = "X:" + std::string(q4e::kMaxHeaderBytes - 4, 'b') + "\r\n";
    int step = 0;
    auto readSplit = [&](std::string &buf) {
      if (step == 0) buf += exactLine;
      else if (step == 1) buf += '\r';
      else if (step == 2) buf += '\n';
      else return false;
      ++step;
      return true;
    };
    std::string raw = "0\r\n", out;
    q4e::HttpError err{};
    check("chunked:trailer-exact-cap-split", q4e::decodeChunkedBody(raw, 0, out, err, readSplit) && out.empty(),
          err.message);
  }
  expectOk("chunked:single", "5\r\nhello\r\n0\r\n\r\n", "hello");
  expectOk("chunked:ext", "5;ext=1;foo=bar\r\nhello\r\n6 ; x\r\n world\r\n0;last\r\n\r\n", "hello world");
  expectOk("chunked:hex-case", "a\r\n0123456789\r\nA\r\nabcdefghij\r\n0\r\n\r\n", "0123456789abcdefghij");
  expectErr("chunked:overflow", "14\r\n" + std::string(20, 'x') + "\r\nFFFFFFFFFFFFFFEC\r\n", 413,
            "request body exceeds maximum size");
  expectErr("chunked:too-large", "1000001\r\n", 413, "request body exceeds maximum size");
  expectErr("chunked:header-too-long", std::string(130, 'a'), 400, "malformed chunk header");
  expectErr("chunked:empty-size", "\r\n", 400, "invalid chunk size");
  expectErr("chunked:long-size-line", "5;" + std::string(127, 'a') + "\r\nhello\r\n0\r\n\r\n", 400,
            "malformed chunk header");
  expectErr("chunked:non-hex", "xyz\r\n", 400, "invalid chunk size");
  expectErr("chunked:neg-size", "-1\r\n", 400, "invalid chunk size");
  expectErr("chunked:neg-zero", "-0\r\n", 400, "invalid chunk size");
  expectErr("chunked:plus-size", "+5\r\nhello\r\n0\r\n\r\n", 400, "invalid chunk size");
  expectErr("chunked:0x-prefix", "0x5\r\nhello\r\n0\r\n\r\n", 400, "invalid chunk size");
  expectErr("chunked:missing-crlf", "5\r\nhelloXX0\r\n\r\n", 400, "missing CRLF after chunk payload");
  expectErr("chunked:missing-lf", "5\r\nhello\rX0\r\n\r\n", 400, "missing CRLF after chunk payload");
  expectErr("chunked:eof-header", "5", 400, "unexpected EOF in chunked body");
  expectErr("chunked:eof-payload", "5\r\nhel", 400, "unexpected EOF in chunk payload");

  // pos past end must be rejected cleanly.
  {
    std::string raw = "0\r\n\r\n";
    std::string out;
    q4e::HttpError err{};
    const bool ok = q4e::decodeChunkedBody(raw, raw.size() + 1, out, err);
    check("chunked:pos-oob", !ok && err.status == 400 && err.message == "unexpected EOF in chunked body",
          "pos > raw.size() must return 400");
  }

  // The wire bytes of tiny chunks with long extensions must not pile up.
  {
    const std::string chunk = "1;" + std::string(120, 'a') + "\r\nx\r\n";
    size_t sent = 0, most = 0;
    const auto readMore = [&](std::string &buf) {
      buf += sent++ < 10000 ? chunk : "0\r\n\r\n";
      most = std::max(most, buf.size());
      return true;
    };
    std::string raw, out;
    q4e::HttpError err{};
    check("chunked:pile-up", q4e::decodeChunkedBody(raw, 0, out, err, readMore) && out == std::string(10000, 'x'),
          err.message);
    check("chunked:pile-up", most < 2 * q4e::kMaxHeaderBytes, std::to_string(most) + " bytes held");
  }

  // A size line that never ends must be refused after 128 bytes, even while the peer keeps sending.
  {
    std::string raw;
    std::string out;
    q4e::HttpError err{};
    auto endless = [](std::string &buf) {
      buf += 'a';
      return buf.size() < 1000;
    };
    const bool ok = q4e::decodeChunkedBody(raw, 0, out, err, endless);
    check("chunked:endless-header", !ok && err.message == "malformed chunk header" && raw.size() == 130, err.message);
  }

  // Randomized multi-chunk round-trips fed incrementally (including 1 byte at a time).
  for (int trial = 0; trial < 200; ++trial) {
    std::string expected;
    std::string wire;
    const size_t chunks = size_t(rng() % 12);
    for (size_t c = 0; c < chunks; ++c) {
      const size_t len = 1 + size_t(rng() % 64);
      std::string payload;
      payload.reserve(len);
      for (size_t i = 0; i < len; ++i) payload += char(rng() & 0xFF);
      char hdr[32];
      std::snprintf(hdr, sizeof hdr, (rng() & 1) ? "%zx\r\n" : "%zX;e=%llu\r\n", len,
                    static_cast<unsigned long long>(rng() % 100));
      wire += hdr;
      wire += payload;
      wire += "\r\n";
      expected += payload;
    }
    wire += "0\r\n\r\n";

    std::string raw;
    size_t feedPos = 0;
    const size_t feedStep = (trial % 4 == 0) ? 1 : 1 + size_t(rng() % 17);
    auto readMore = [&](std::string &buf) -> bool {
      if (feedPos >= wire.size()) return false;
      const size_t take = std::min(feedStep, wire.size() - feedPos);
      buf.append(wire, feedPos, take);
      feedPos += take;
      return true;
    };
    std::string out;
    q4e::HttpError err{};
    const bool ok = q4e::decodeChunkedBody(raw, 0, out, err, readMore);
    if (!ok || out != expected) {
      fail("chunked:random", ok ? "decoded mismatch" : err.message);
      return;
    }
  }
}

void testSendQueue(std::mt19937_64 &rng) {
  // Differential test against a naive std::string queue under random append and partial send sizes.
  q4e::SendQueue q;
  std::string ref;
  std::string drainedQ;
  std::string drainedRef;

  for (int step = 0; step < 5000; ++step) {
    if ((rng() % 3) != 0) {
      const size_t n = size_t(rng() % 256);
      std::string chunk(n, '\0');
      for (char &c : chunk) c = char(rng() & 0xFF);
      if (rng() & 1) q.append(chunk);
      else q.append(chunk.data(), chunk.size());
      ref += chunk;
    } else {
      const size_t maxSend = size_t(rng() % 300);
      const bool ok = q.drainOnce([&](const char *data, size_t avail) -> std::ptrdiff_t {
        const size_t n = std::min(maxSend, avail);
        drainedQ.append(data, n);
        return std::ptrdiff_t(n);
      });
      check("SendQueue", ok, "drainOnce returned false below cap");
      const size_t n = std::min(maxSend, ref.size());
      drainedRef.append(ref, 0, n);
      ref.erase(0, n);
    }

    if (q.size() != ref.size() || q.empty() != ref.empty() || std::string(q.data(), q.size()) != ref) {
      fail("SendQueue", "queue state diverged from reference");
      return;
    }
  }

  // Drain remainder and compare total byte stream.
  while (!q.empty()) {
    const bool ok = q.drainOnce([&](const char *data, size_t avail) -> std::ptrdiff_t {
      drainedQ.append(data, avail);
      return std::ptrdiff_t(avail);
    });
    check("SendQueue", ok, "final drain returned false");
  }
  drainedRef += ref;
  check("SendQueue", drainedQ == drainedRef, "drained byte stream mismatch");

  // Writer error propagation.
  q.append("abc");
  check("SendQueue", !q.drainOnce([](const char *, size_t) -> std::ptrdiff_t { return -1; }), "error returns false");
  check("SendQueue", q.size() == 3, "error preserves buffered bytes");

  // Custom maxBytes cap and kMaxBodyBytes cap.
  q4e::SendQueue capped;
  capped.append(std::string(100, 'a'));
  check("SendQueue", !capped.drainOnce([](const char *, size_t) -> std::ptrdiff_t { return 0; }, 99), "over custom cap");
  check("SendQueue", capped.drainOnce([](const char *, size_t) -> std::ptrdiff_t { return 0; }, 100), "at custom cap");

  q4e::SendQueue big;
  big.append(std::string(q4e::kMaxBodyBytes, 'z'));
  check("SendQueue", big.drainOnce([](const char *, size_t) -> std::ptrdiff_t { return 0; }), "at kMaxBodyBytes");
  big.append("!");
  check("SendQueue", !big.drainOnce([](const char *, size_t) -> std::ptrdiff_t { return 0; }), "over kMaxBodyBytes");
}

void testMiscHelpers() {
  check("toLowerAscii", q4e::toLowerAscii("AbC-123") == "abc-123", "lowercase");
  check("errorBody", q4e::parseJson(q4e::errorBody("t", "m")).isObject(), "valid json error body");

  q4e::HttpRequest req;
  q4e::HttpError err{};
  check("parseHttpRequestHeader",
        q4e::parseHttpRequestHeader("POST /v1/chat/completions?foo=bar HTTP/1.1\r\nContent-Type: application/json\r\nX-A: 1",
                                    req, err) &&
            req.method == "POST" && req.path == "/v1/chat/completions" && req.query == "foo=bar" &&
            req.headers.at("content-type") == "application/json" && req.headers.at("x-a") == "1",
        "header parse");

  // `want` is the body that a request with these headers has, or why it is refused.
  const auto expectBody = [](const std::string &headers, const std::string &want) {
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds)) return fail("readHttpRequest", "no socket pair");
    q4e::HttpRequest got;
    q4e::HttpError refused{};
    const bool sent = q4e::sendAll(fds[0], "POST / HTTP/1.1\r\n" + headers + "\r\n\r\nhello");
    close(fds[0]);
    const bool ok = sent && q4e::readHttpRequest(fds[1], got, refused);
    close(fds[1]);
    const std::string &outcome = ok ? got.body : refused.message;
    check("readHttpRequest", outcome == want, headers + ": " + outcome);
  };
  expectBody("Content-Length: 5", "hello");
  expectBody("Content-Length: 5\r\nContent-Length: 5", "hello");
  expectBody("Content-Length: 5\r\nContent-Length: 2", "conflicting Content-Length headers");
  for (const char *length : {"", "+5", "-0", "-18446744073709551611", "0x5", "5 5"})
    expectBody(std::string("Content-Length: ") + length, "invalid Content-Length");

  // The header has to come within a second here. A chunked body that keeps coming gets longer.
  const auto sendSlowly = [](const std::vector<std::string> &parts) {
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds)) return std::string("no socket pair");
    std::thread client([&] {
      for (const std::string &part : parts) {
        if (!q4e::sendAll(fds[0], part)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
      }
      shutdown(fds[0], SHUT_WR);
    });
    q4e::HttpRequest got;
    q4e::HttpError refused{};
    const bool ok = q4e::readHttpRequest(fds[1], got, refused, 1);
    shutdown(fds[1], SHUT_RD);
    client.join();
    close(fds[0]);
    close(fds[1]);
    return ok ? got.body : refused.message;
  };
  const std::string head = "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n", x = "1\r\nx\r\n";
  const std::string slowBody = sendSlowly({head + "\r\n", x, x, x, x, x, "0\r\n\r\n"});
  check("readHttpRequest", slowBody == "xxxxx", "a slow chunked body: " + slowBody);
  const std::string slowHead = sendSlowly({head, "A: 1\r\n", "B: 1\r\n", "C: 1\r\n", "D: 1\r\n", "\r\n0\r\n\r\n"});
  check("readHttpRequest", slowHead == "empty or truncated HTTP request", "a slow header: " + slowHead);
}

// Requests get the model in the order in which they joined, also when their waits time out.
void testModelQueue() {
  using std::chrono::milliseconds;
  q4e::ModelQueue queue;
  std::optional<q4e::ModelQueue::Turn> running(std::in_place, queue);
  check("model queue", running->waitFor(milliseconds(0)), "an empty queue makes nobody wait");
  std::vector<int> served; // only the request that has the model writes here
  std::vector<std::thread> requests;
  for (int i = 0; i < 8; ++i) {
    std::promise<void> joined;
    std::future<void> hasJoined = joined.get_future();
    requests.emplace_back([&queue, &served, i, joined = std::move(joined)]() mutable {
      q4e::ModelQueue::Turn turn(queue);
      joined.set_value();
      if (i == 3) return; // its client is gone
      while (!turn.waitFor(milliseconds(1 + i % 3))) {}
      served.push_back(i);
      std::this_thread::sleep_for(milliseconds(10));
    });
    hasJoined.wait();
  }
  std::this_thread::sleep_for(milliseconds(20));
  running.reset();
  for (std::thread &request : requests) request.join();
  std::string order;
  for (const int i : served) order += std::to_string(i);
  check("model queue", order == "0124567", "served in the order " + order);
}

void testChatRequest() {
  const auto parse = [](const std::string &content, const std::string &more = "") {
    return q4e::parseChatRequest(R"({"messages":[{"role":"user","content":)" + content + "}]" + more + "}", "m");
  };
  check("chat", parse(R"([{"type":"text","text":"a"},{"text":"b"}])").messages.at(0).content == "ab", "text parts");
  check("chat", parse(R"([{"type":"refusal","refusal":"No."}])").messages.at(0).content == "No.", "a refusal part");
  for (const char *part : {R"({"type":"image_url","image_url":{"url":"data:x"}})", R"({"type":"text"})",
                           R"({"type":"text","text":5})", R"({"type":"input_audio","text":"a"})"})
    check("chat", refusal([&] { parse(std::string("[") + part + "]"); }) == "message content parts must be text", part);

  check("chat", parse("\"a\"", R"(,"top_k":4294967297)").sampling.topK == UINT32_MAX, "a huge top_k must not wrap");
  check("chat", parse("\"a\"", R"(,"top_k":40)").sampling.topK == 40, "top_k");
  check("chat", refusal([&] { parse("\"a\"", R"(,"max_tokens":2000000)"); }) ==
                    "max_tokens must be an integer from 0 to 1000000", "the limit of max_tokens");
}

q4e::ChatRequest chatRequest(bool stream, const std::vector<std::string> &stop = {}, const char *effort = "off") {
  q4e::ChatRequest req;
  req.model = "qwen \"4\"";
  req.stream = stream;
  req.stop = stop;
  req.reasoningEffort = effort;
  return req;
}

// The whole response to a request whose reply is these tokens, as far as a stop string lets them come.
std::string respond(const q4e::ChatRequest &req, const std::vector<std::string> &tokens,
                    const q4e::GenerationStats &stats = {}, const std::string &extraHeaders = "") {
  q4e::ChatReply reply(req, "chatcmpl-1", 1700000000, extraHeaders);
  std::string bytes = reply.start();
  for (const std::string &token : tokens) {
    bytes += reply.add(token);
    if (reply.stopped()) break;
  }
  return bytes + reply.finish(stats);
}

// What a client reads out of a response.
struct Received {
  std::string reasoning, content, finishReason;
  bool hasReasoning = false; // also when it is empty
  size_t texts = 0;          // chunks after the first with a text, also an empty one
};

Received receive(const std::string &response) {
  Received r;
  const auto read = [&r](const q4e::JsonValue &json, const char *part) {
    const q4e::JsonValue &choice = json.get("choices")->arr.at(0);
    const q4e::JsonValue *reasoning = choice.get(part)->get("reasoning_content");
    const q4e::JsonValue *content = choice.get(part)->get("content");
    if (reasoning) r.reasoning += reasoning->str;
    if (content) r.content += content->str;
    r.hasReasoning |= reasoning != nullptr;
    r.texts += (reasoning || content) && !choice.get(part)->get("role");
    r.finishReason += choice.get("finish_reason")->str;
  };
  const size_t bodyAt = response.find("\r\n\r\n") + 4;
  const std::string head = response.substr(0, bodyAt), body = response.substr(bodyAt);
  if (head.find("text/event-stream") == std::string::npos) {
    const std::string length = "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    check("reply", head.find(length) != std::string::npos, "wrong Content-Length in " + head);
    read(q4e::parseJson(body), "message");
    return r;
  }
  const std::string done = "data: [DONE]\n\n";
  if (!body.ends_with(done)) {
    fail("reply", "the stream does not end with [DONE]");
    return r;
  }
  for (size_t at = 0; at + done.size() < body.size();) {
    const size_t end = body.find("\n\n", at);
    check("reply", body.compare(at, 6, "data: ") == 0, "an event does not begin with data:");
    read(q4e::parseJson(body.substr(at + 6, end - at - 6)), "delta");
    at = end + 2;
  }
  return r;
}

void testReplyBytes() {
  const std::string cors = q4e::corsHeadersFor("http://localhost:3000");
  const q4e::GenerationStats stats{.promptTokens = 38, .cachedTokens = 8, .generated = 5, .cycles = 3, .drafted = 21,
                                   .accepted = 2, .firstEmission = 1, .ttft = 0.25, .decode = 0.125};
  const std::string statistics =
      R"("usage":{"prompt_tokens":38,"completion_tokens":5,"total_tokens":43},)"
      R"("timings":{"prompt_n":30,"prompt_ms":250.000,"prompt_per_second":120.000,"predicted_n":5,"predicted_ms":125.000,)"
      R"("predicted_per_second":32.000,"ttft_ms":250.000,"cache_n":8,"draft_n":21,"draft_n_accepted":2,"cycles":3,)"
      R"("accepted_per_cycle":0.6667},"metrics":{"speculation":{"cycles":3,"drafted":21,"accepted":2,)"
      R"("accepted_per_cycle":0.6667}}})";
  const std::vector<std::string> tokens = {"The", " \"user\"", "</think>", "4", "2"};

  const std::string streamHead = "HTTP/1.1 200 OK\r\n"
                                 "Content-Type: text/event-stream\r\n"
                                 "Cache-Control: no-cache\r\n"
                                 "Access-Control-Allow-Origin: http://localhost:3000\r\n"
                                 "Vary: Origin\r\n"
                                 "Connection: close\r\n\r\n";
  const std::string chunk = R"(data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,)"
                            R"("model":"qwen \"4\"","choices":[{"index":0,"delta":)";
  const std::string start = streamHead + chunk + R"({"role":"assistant","content":""},"finish_reason":null}]})" + "\n\n";
  const std::string streamed = respond(chatRequest(true, {}, "high"), tokens, stats, cors);
  check("reply:stream",
        streamed == start + chunk + R"({"reasoning_content":"The"},"finish_reason":null}]})" + "\n\n" +
                        chunk + R"({"reasoning_content":" \"user\""},"finish_reason":null}]})" + "\n\n" +
                        chunk + R"({"content":"4"},"finish_reason":null}]})" + "\n\n" +
                        chunk + R"({"content":"2"},"finish_reason":null}]})" + "\n\n" +
                        chunk + R"({},"finish_reason":"length"}],)" + statistics + "\n\n" + "data: [DONE]\n\n",
        streamed);

  const auto jsonHead = [](const std::string &status, const std::string &body) {
    return "HTTP/1.1 " + status + "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
           "\r\nAccess-Control-Allow-Origin: http://localhost:3000\r\nVary: Origin\r\nConnection: close\r\n\r\n";
  };
  const std::string body = R"({"id":"chatcmpl-1","object":"chat.completion","created":1700000000,"model":"qwen \"4\"",)"
                           R"("choices":[{"index":0,"message":{"role":"assistant","content":"42",)"
                           R"("reasoning_content":"The \"user\""},"finish_reason":"length"}],)" +
                           statistics;
  const std::string plain = respond(chatRequest(false, {}, "high"), tokens, stats, cors);
  check("reply:plain", plain == jsonHead("200 OK", body) + body, plain);

  // A reply of one token has no draft cycles and no time after its first token.
  const std::string one =
      respond(chatRequest(false), {"a"}, {.promptTokens = 41, .generated = 1, .firstEmission = 1, .ttft = 0.5}, cors);
  const std::string zeros = R"("predicted_n":1,"predicted_ms":0.000,"predicted_per_second":0.000,"ttft_ms":500.000,)"
                            R"("cache_n":0,"draft_n":0,"draft_n_accepted":0,"cycles":0,"accepted_per_cycle":0.0000})";
  check("reply:one token", one.find(zeros) != std::string::npos, one);

  // After an error the text held back for a stop string stays out of the reply.
  const std::string error = R"({"error":{"message":"GPU command failed","type":"internal_error"}})";
  const std::string streamedError =
      start + chunk + R"({"content":"1"},"finish_reason":null}]})" + "\n\n" + "data: " + error + "\n\n";
  const std::string plainError = jsonHead("500 Internal Server Error", error) + error;
  for (const bool stream : {true, false}) {
    q4e::ChatReply reply(chatRequest(stream, {"abc"}), "chatcmpl-1", 1700000000, cors);
    const std::string failed = reply.start() + reply.add("1ab") + reply.fail("GPU command failed");
    check("reply:error", failed == (stream ? streamedError : plainError), failed);
  }
}

void testReplyText() {
  struct Case {
    const char *name;
    std::vector<std::string> stop;
    const char *effort;
    std::vector<std::string> tokens;
    std::string reasoning, content;
    const char *finishReason;
    size_t texts; // when streamed
  };
  const std::string cut = "\xEF\xBF\xBD"; // U+FFFD, for a character that did not come whole
  const std::vector<Case> cases = {
      {"no tokens", {}, "off", {}, "", "", "length", 0},

      {"stop inside a token", {"5"}, "off", {"4, 5, 6"}, "", "4, ", "stop", 1},
      {"stop over several tokens", {", 5"}, "off", {"4", ",", " 5", ", 6"}, "", "4", "stop", 1},
      {"stop at the first token", {"4"}, "off", {"4", "5"}, "", "", "stop", 0},
      {"the earliest of two stops", {"cd", "bc"}, "off", {"abcd"}, "", "a", "stop", 1},
      {"the stop that is complete first", {"bcd", "c"}, "off", {"a", "b", "c", "d"}, "", "ab", "stop", 1},
      {"a stop that only begins", {"abc"}, "off", {"ab", "d", "e"}, "", "abde", "length", 3},
      {"a stop that begins at the end", {"abc"}, "off", {"xab"}, "", "xab", "length", 2},

      {"reasoning off", {}, "off", {"Hm", "</think>", "42"}, "", "Hm</think>42", "length", 3},
      {"reasoning cut", {}, "low", {"H", "m"}, "Hm", "", "length", 2},
      {"reasoning empty", {}, "high", {"</think>", "42"}, "", "42", "length", 1},
      {"reasoning ends once", {}, "high", {"a", "</think>", "b", "</think>"}, "a", "b</think>", "length", 3},
      {"only the token ends it", {}, "high", {"a", "</", "think>", "b"}, "a</think>b", "", "length", 4},
      {"stop at the end of the reasoning", {"</think>"}, "high", {"Hm", "</think>", "42"}, "Hm", "", "stop", 1},
      {"stop inside the reasoning", {"m"}, "high", {"Hm", "</think>", "42"}, "H", "", "stop", 1},
      {"held back at the end of the reasoning", {"m4"}, "high", {"Hm", "</think>", "42"}, "Hm", "42", "length", 4},

      {"a character over two tokens", {}, "off", {"a\xC3", "\xA9", "b"}, "", "a\xC3\xA9" "b", "length", 3},
      {"a character cut by the end", {}, "off", {"a", "\xF0\x9F"}, "", "a" + cut, "length", 2},
      {"a character cut by a stop", {"x"}, "off", {"a", "\xC3", "x"}, "", "a" + cut, "stop", 2},
      {"a character cut by the reasoning's end", {}, "high", {"\xE6\x97", "</think>", "b"}, cut, "b", "length", 2},
      {"held back inside a character", {"xyz"}, "off", {"\xE6\x97\xA5\xE6\x9C\xAC"}, "", "\xE6\x97\xA5\xE6\x9C\xAC",
       "length", 2},
  };
  for (const Case &c : cases) {
    for (const bool stream : {true, false}) {
      const Received r = receive(respond(chatRequest(stream, c.stop, c.effort), c.tokens));
      const std::string name = std::string("reply:") + c.name + (stream ? ", streamed" : ", plain");
      check(name.c_str(), r.reasoning == c.reasoning && r.content == c.content && r.finishReason == c.finishReason,
            "reasoning '" + r.reasoning + "', content '" + r.content + "', " + r.finishReason);
      if (stream) check(name.c_str(), r.texts == c.texts, std::to_string(r.texts) + " chunks with text");
      else check(name.c_str(), r.hasReasoning == !c.reasoning.empty(), "reasoning_content is there when it is empty");
    }
  }

  // The model's own stop tokens end a reply too.
  const Received ended = receive(respond(chatRequest(true), {"a"}, {.stopped = true}));
  check("reply:stop token", ended.finishReason == "stop", ended.finishReason);
}

// Any tokens, also ones that no model would give: both kinds of reply have the text of a reference that keeps
// everything and holds nothing back.
void testReplyRandom(std::mt19937_64 &rng) {
  static const std::vector<std::string> pieces = {"a", "b", "ab", "ba", "aab", "</think>", "</", "think>", "\n", "\"",
                                                  "\xC3", "\xA9", "\xF0\x9F", "\x9A\x80", "\xE6\x97\xA5", "\xE6", "\xFF"};
  const auto pick = [&rng] { return pieces[rng() % pieces.size()]; };
  size_t stops = 0, both = 0;
  for (int trial = 0; trial < 20000; ++trial) {
    std::vector<std::string> stop(rng() % 3), tokens(rng() % 24);
    for (std::string &s : stop) {
      s = pick();
      while (rng() % 2) s += pick();
    }
    for (std::string &s : tokens) s = pick();
    const char *effort = rng() % 2 ? "high" : "off";

    std::string reasoning, content;
    std::string *part = effort[0] == 'h' ? &reasoning : &content;
    bool stopped = false;
    for (const std::string &token : tokens) {
      *part += token;
      size_t match = std::string::npos;
      for (const std::string &s : stop) match = std::min(match, part->find(s));
      stopped = match != std::string::npos;
      if (stopped) {
        part->resize(match);
        break;
      }
      if (part == &reasoning && token == "</think>") {
        reasoning.resize(reasoning.size() - token.size());
        part = &content;
      }
    }
    stops += stopped;
    both += !reasoning.empty() && !content.empty();

    for (const bool stream : {true, false}) {
      const Received r = receive(respond(chatRequest(stream, stop, effort), tokens));
      if (r.reasoning != q4e::validUtf8(reasoning) || r.content != q4e::validUtf8(content) ||
          r.finishReason != (stopped ? "stop" : "length")) {
        fail("reply:random", "trial " + std::to_string(trial) + (stream ? " streamed" : " plain"));
        return;
      }
    }
  }
  check("reply:random", stops > 2000 && both > 2000, "too few replies with a stop, or with reasoning and content");
}

void testSecurityHardening() {
  // JSON node-count cap prevents memory amplification bombs.
  {
    std::string bomb = "[";
    for (size_t i = 0; i <= q4e::kMaxJsonNodes; ++i) {
      if (i) bomb += ',';
      bomb += '0';
    }
    bomb += ']';
    bool threw = false;
    try {
      (void)q4e::parseJson(bomb);
    } catch (const std::exception &) {
      threw = true;
    }
    check("sec:json-node-cap", threw, "expected parseJson to reject node bomb");
  }

  // Chat stop limits and content part type check.
  auto chatThrows = [](const std::string &body) {
    try {
      (void)q4e::parseChatRequest(body, "qwen4");
      return false;
    } catch (const std::exception &) {
      return true;
    }
  };
  check("sec:stop-count-cap",
        chatThrows(R"({"messages":[{"role":"user","content":"hi"}],"stop":["1","2","3","4","5","6","7","8","9"]})"),
        "expected >8 stop strings to throw");
  check("sec:stop-len-cap",
        chatThrows("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stop\":\"" + std::string(300, 'x') + "\"}"),
        "expected >256-byte stop string to throw");
  check("sec:content-type-nonstring",
        chatThrows(R"({"messages":[{"role":"user","content":[{"type":123,"text":"hi"}]}]})"),
        "expected non-string content part type to throw");

  // Strict HTTP request-line and header parsing.
  auto hdrErr = [](const std::string &block) {
    q4e::HttpRequest req{};
    q4e::HttpError err{};
    return !q4e::parseHttpRequestHeader(block, req, err) && err.status == 400;
  };
  check("sec:http-te-and-cl",
        hdrErr("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 4"),
        "expected TE+CL to fail with 400");
  check("sec:http-dup-te",
        hdrErr("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: identity"),
        "expected duplicate TE to fail with 400");
  check("sec:http-header-no-colon",
        hdrErr("GET /health HTTP/1.1\r\nBadHeaderLine"),
        "expected malformed header line to fail with 400");
  check("sec:http-header-ws-before-colon",
        hdrErr("GET /health HTTP/1.1\r\nHost : localhost"),
        "expected whitespace before colon to fail with 400");
  check("sec:http-bad-version",
        hdrErr("GET /health HTTP/2.0\r\nHost: localhost"),
        "expected unsupported HTTP version to fail with 400");
  check("sec:http-extra-reqline-token",
        hdrErr("GET /health HTTP/1.1 EXTRA\r\nHost: localhost"),
        "expected extra request-line token to fail with 400");

  // Host header parsing and allowlist checks.
  check("sec:strip-host-port", q4e::stripHostPort("127.0.0.1:8123") == "127.0.0.1", "IPv4 with port");
  check("sec:strip-host-port", q4e::stripHostPort("LOCALHOST:8123") == "localhost", "uppercase hostname with port");
  check("sec:strip-host-port", q4e::stripHostPort("[::1]:8123") == "::1", "bracketed IPv6 with port");
  check("sec:strip-host-port", q4e::stripHostPort("[::1]") == "::1", "bracketed IPv6 without port");
  check("sec:strip-host-port", q4e::stripHostPort("::1") == "::1", "bare IPv6");
  check("sec:strip-host-port", q4e::stripHostPort("localhost:") == "localhost", "empty port allowed per RFC 3986");
  check("sec:strip-host-port", q4e::stripHostPort("[::1]:") == "::1", "IPv6 empty port allowed per RFC 3986");
  check("sec:strip-host-port", q4e::stripHostPort("localhost:0").empty(), "port 0 rejected");
  check("sec:strip-host-port", q4e::stripHostPort("[::1").empty(), "unclosed IPv6 bracket");
  check("sec:strip-host-port", q4e::stripHostPort("[::1]evil").empty(), "trailing garbage after IPv6 bracket");
  check("sec:strip-host-port", q4e::stripHostPort("").empty(), "empty host");

  // Default loopback bind allows loopback variants and rejects others.
  for (const char *h : {"127.0.0.1", "127.0.0.1:8123", "localhost", "LOCALHOST:8123", "localhost.", "[::1]", "[::1]:8123", "::1"})
    check("sec:allowed-host-loopback", q4e::isAllowedHost(h, "127.0.0.1"), std::string("loopback should allow ") + h);
  for (const char *h : {"evil.example", "127.0.0.2", "host.docker.internal", "macbook.local", "", "[::1", "[::1]evil"})
    check("sec:allowed-host-loopback-reject", !q4e::isAllowedHost(h, "127.0.0.1"), std::string("loopback should reject ") + h);

  // Bracketed IPv6 loopback bind behaves the same.
  check("sec:allowed-host-ipv6-bind", q4e::isAllowedHost("[::1]:8123", "[::1]"), "bracketed IPv6 bind");
  check("sec:allowed-host-ipv6-bind", q4e::isAllowedHost("localhost:8123", "::1"), "IPv6 loopback accepts localhost");

  // Explicit --allowed-host allowlist.
  const std::vector<std::string> extra = {"host.docker.internal", "MyMac.local:8123"};
  check("sec:allowed-host-extra", q4e::isAllowedHost("host.docker.internal:8123", "127.0.0.1", extra),
        "allowed-host with port");
  check("sec:allowed-host-extra", q4e::isAllowedHost("HOST.DOCKER.INTERNAL", "127.0.0.1", extra),
        "allowed-host case-insensitive");
  check("sec:allowed-host-extra", q4e::isAllowedHost("mymac.local", "127.0.0.1", extra),
        "allowed-host entry with port");
  check("sec:allowed-host-extra", !q4e::isAllowedHost("other.local", "127.0.0.1", extra),
        "unlisted host still rejected");

  // Wildcard binds disable Host restriction when allowedHosts is empty.
  for (const char *bind : {"0.0.0.0", "::", ""})
    check("sec:allowed-host-wildcard", q4e::isAllowedHost("evil.example", bind), std::string("wildcard bind ") + bind);
  // Wildcard binds with --allowed-host keep loopback allowed and reject unlisted hosts.
  for (const char *bind : {"0.0.0.0", "::", ""}) {
    check("sec:allowed-host-wildcard-extra", q4e::isAllowedHost("localhost:8123", bind, extra),
          std::string("wildcard+extra allows localhost on ") + bind);
    check("sec:allowed-host-wildcard-extra", q4e::isAllowedHost("127.0.0.1:8123", bind, extra),
          std::string("wildcard+extra allows 127.0.0.1 on ") + bind);
    check("sec:allowed-host-wildcard-extra", q4e::isAllowedHost("host.docker.internal:8123", bind, extra),
          std::string("wildcard+extra allows listed host on ") + bind);
    check("sec:allowed-host-wildcard-extra", !q4e::isAllowedHost("192.168.1.5:8123", bind, extra),
          std::string("wildcard+extra rejects unlisted LAN IP on ") + bind);
    check("sec:allowed-host-wildcard-extra", !q4e::isAllowedHost("evil.example", bind, extra),
          std::string("wildcard+extra rejects unlisted host on ") + bind);
  }

  // Non-loopback specific bind accepts only itself and explicit allowedHosts.
  check("sec:allowed-host-specific", q4e::isAllowedHost("192.168.1.5:8123", "192.168.1.5"), "specific bind self");
  check("sec:allowed-host-specific", !q4e::isAllowedHost("localhost:8123", "192.168.1.5"),
        "specific bind rejects localhost");
  check("sec:allowed-host-specific", q4e::isAllowedHost("host.docker.internal", "192.168.1.5", extra),
        "specific bind accepts allowed-host");

  // Other spellings of an address are checked as the address that the server listens on.
  const auto bound = [](const char *host) {
    const int fd = q4e::bindListenSocket(host, 0);
    const std::string address = q4e::boundHost(fd);
    close(fd);
    return address;
  };
  check("sec:bound-host", bound("0") == "0.0.0.0", "0 listens on " + bound("0"));
  check("sec:bound-host", bound("127.1") == "127.0.0.1", "127.1 listens on " + bound("127.1"));
  check("sec:bound-host", q4e::isAllowedHost("localhost:8123", bound("127.1")), "127.1 accepts localhost");
  check("sec:bound-host", !q4e::isAllowedHost("evil.example", bound("127.1")), "127.1 rejects other names");
  // An empty address would count as a wildcard, which accepts every name.
  check("sec:bound-host", !refusal([] { (void)q4e::boundHost(-1); }).empty(), "no address must be an error");
}

} // namespace

int main() {
  std::mt19937_64 rng(0x5EED123456789ABCull);
  testUtf8AndJsonEscape(rng);
  testCompleteUtf8Prefix(rng);
  testChunkedDecoder(rng);
  testSendQueue(rng);
  testMiscHelpers();
  testModelQueue();
  testChatRequest();
  testSecurityHardening();
  testReplyBytes();
  testReplyText();
  testReplyRandom(rng);
  std::printf("server_proto_test: %d failed\n", gFailures);
  return gFailures != 0;
}
