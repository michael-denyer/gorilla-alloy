#include "tokenizer.hpp"

#include "gguf.hpp"

#include <algorithm>
#include <climits>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace q4e {
namespace {

#include "unicode_tables.inc"

template <size_t N> bool inRanges(const uint32_t (&r)[N][2], uint32_t cp) {
  size_t lo = 0, hi = N;
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    if (cp < r[mid][0]) hi = mid;
    else if (cp > r[mid][1]) lo = mid + 1;
    else return true;
  }
  return false;
}

bool isL(uint32_t c) { return inRanges(kRangesL, c); }
bool isM(uint32_t c) { return inRanges(kRangesM, c); }
bool isN(uint32_t c) { return inRanges(kRangesN, c); }
bool isSpace(uint32_t c) {
  return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
bool isNewline(uint32_t c) { return c == '\r' || c == '\n'; }

// Code points with their byte offsets; offs has one extra entry, the end.
struct Utf8 {
  std::vector<uint32_t> cps;
  std::vector<size_t> offs;
};

Utf8 decodeUtf8(const std::string &s) {
  Utf8 u;
  size_t i = 0;
  while (i < s.size()) {
    const auto b = static_cast<unsigned char>(s[i]);
    uint32_t cp = b;
    size_t n = 1;
    if (b >= 0xC2 && b <= 0xDF) {
      if (i + 1 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80) {
        n = 2;
        cp = ((b & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
      }
    } else if (b >= 0xE0 && b <= 0xEF) {
      if (i + 2 < s.size()) {
        const auto b1 = static_cast<unsigned char>(s[i + 1]);
        const auto b2 = static_cast<unsigned char>(s[i + 2]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && !((b == 0xE0 && b1 < 0xA0) || (b == 0xED && b1 >= 0xA0))) {
          n = 3;
          cp = ((b & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
        }
      }
    } else if (b >= 0xF0 && b <= 0xF4) {
      if (i + 3 < s.size()) {
        const auto b1 = static_cast<unsigned char>(s[i + 1]);
        const auto b2 = static_cast<unsigned char>(s[i + 2]);
        const auto b3 = static_cast<unsigned char>(s[i + 3]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80 &&
            !((b == 0xF0 && b1 < 0x90) || (b == 0xF4 && b1 >= 0x90))) {
          n = 4;
          cp = ((b & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
        }
      }
    }
    u.cps.push_back(cp);
    u.offs.push_back(i);
    i += n;
  }
  u.offs.push_back(s.size());
  return u;
}

void appendUtf8(std::string &out, uint32_t cp) {
  if (cp < 0x80) out += char(cp);
  else if (cp < 0x800) out += char(0xC0 | (cp >> 6)), out += char(0x80 | (cp & 0x3F));
  else if (cp < 0x10000)
    out += char(0xE0 | (cp >> 12)), out += char(0x80 | ((cp >> 6) & 0x3F)), out += char(0x80 | (cp & 0x3F));
  else
    out += char(0xF0 | (cp >> 18)), out += char(0x80 | ((cp >> 12) & 0x3F)), out += char(0x80 | ((cp >> 6) & 0x3F)),
        out += char(0x80 | (cp & 0x3F));
}

uint32_t lower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

// Length in code points of the match at i, or 0. Mirrors the alternation of
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
//  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
size_t matchAt(const std::vector<uint32_t> &c, size_t i) {
  const size_t n = c.size();
  auto at = [&](size_t k) { return k < n ? c[k] : UINT32_MAX; };
  // contractions
  if (c[i] == '\'' && i + 1 < n) {
    const uint32_t a = lower(at(i + 1)), b = lower(at(i + 2));
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
  }
  auto isLM = [&](size_t k) { return k < n && (isL(c[k]) || isM(c[k])); };
  // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
  {
    const uint32_t x = c[i];
    if (!isNewline(x) && !isL(x) && !isN(x) && isLM(i + 1)) {
      size_t k = i + 1;
      while (isLM(k)) ++k;
      return k - i;
    }
    if (isLM(i)) {
      size_t k = i;
      while (isLM(k)) ++k;
      return k - i;
    }
  }
  if (isN(c[i])) return 1;
  // ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
  {
    auto isP = [&](size_t k) { return k < n && !isSpace(c[k]) && !isL(c[k]) && !isM(c[k]) && !isN(c[k]); };
    size_t s = i;
    if (c[i] == ' ' && isP(i + 1)) s = i + 1;
    if (isP(s)) {
      size_t k = s;
      while (isP(k)) ++k;
      while (k < n && isNewline(c[k])) ++k;
      return k - i;
    }
  }
  if (!isSpace(c[i])) return 1; // unreachable for well-formed classes; keeps progress
  size_t e = i;
  while (e < n && isSpace(c[e])) ++e;
  // \s*[\r\n]+
  for (size_t k = e; k > i; --k)
    if (isNewline(c[k - 1])) return k - i;
  // \s+(?!\S)
  if (e == n) return e - i;
  if (e - i >= 2) return e - i - 1;
  // \s+
  return e - i;
}

} // namespace

std::vector<std::string> Tokenizer::preTokenize(const std::string &text) {
  const Utf8 u = decodeUtf8(text);
  std::vector<std::string> out;
  size_t i = 0;
  while (i < u.cps.size()) {
    const size_t len = matchAt(u.cps, i);
    out.push_back(text.substr(u.offs[i], u.offs[i + len] - u.offs[i]));
    i += len;
  }
  return out;
}

Tokenizer::Tokenizer(const GgufModel &model) {
  // GPT-2 byte-to-unicode table.
  std::vector<int> printable;
  for (int b = '!'; b <= '~'; ++b) printable.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) printable.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) printable.push_back(b);
  std::unordered_map<uint32_t, uint8_t> unicodeToByte;
  int extra = 0;
  for (int b = 0; b < 256; ++b) {
    uint32_t cp;
    if (std::find(printable.begin(), printable.end(), b) != printable.end()) cp = uint32_t(b);
    else cp = uint32_t(256 + extra++);
    byteToUnicode_[b].clear();
    appendUtf8(byteToUnicode_[b], cp);
    unicodeToByte[cp] = uint8_t(b);
  }

  vocab_ = model.metaStrings("tokenizer.ggml.tokens");
  const std::vector<uint64_t> types = model.metaUs("tokenizer.ggml.token_type");
  if (types.size() != vocab_.size()) throw std::runtime_error("tokenizer.ggml.tokens and token_type differ in length");
  bytes_.resize(vocab_.size());
  for (uint32_t t = 0; t < vocab_.size(); ++t) {
    ids_.emplace(vocab_[t], t);
    const bool special = types[t] == 3 || types[t] == 4;
    if (special) {
      bytes_[t] = vocab_[t];
      if (!vocab_[t].empty()) specials_.push_back(vocab_[t]); // encode() would match an empty one without end
      continue;
    }
    const Utf8 u = decodeUtf8(vocab_[t]);
    for (uint32_t cp : u.cps) {
      auto it = unicodeToByte.find(cp);
      if (it == unicodeToByte.end()) { bytes_[t] = vocab_[t]; break; }
      bytes_[t] += char(it->second);
    }
  }
  std::sort(specials_.begin(), specials_.end(), [](auto &a, auto &b) { return a.size() > b.size(); });
  for (auto &s : specials_)
    if (s != "<|im_start|>" && s != "<|im_end|>" && s != "<|endoftext|>") messageSpecials_.push_back(s);
  const auto &merges = model.metaStrings("tokenizer.ggml.merges");
  for (uint32_t r = 0; r < merges.size(); ++r) mergeRank_.emplace(merges[r], r);
}

uint32_t Tokenizer::id(const std::string &token) const {
  auto it = ids_.find(token);
  if (it == ids_.end()) throw std::runtime_error("unknown token " + token);
  return it->second;
}

std::string Tokenizer::decode(uint32_t token) const { return token < bytes_.size() ? bytes_[token] : std::string(); }

void Tokenizer::encodeWord(const std::string &word, std::vector<uint32_t> &out) const {
  std::string mapped;
  for (unsigned char b : word) mapped += byteToUnicode_[b];
  if (auto it = ids_.find(mapped); it != ids_.end()) {
    const std::string &tok = vocab_[it->second];
    if (std::find(specials_.begin(), specials_.end(), tok) == specials_.end()) {
      out.push_back(it->second);
      return;
    }
  }
  // A part is named by its offset in `mapped`. A merge moves the left part's end and
  // removes the right part by setting its end to 0.
  if (mapped.size() >= UINT32_MAX) throw std::runtime_error("tokenizer word exceeds maximum length");
  const uint32_t size = uint32_t(mapped.size());
  std::vector<uint32_t> end(size), previous(size + 1);
  uint32_t at = 0;
  for (unsigned char b : word) {
    end[at] = at + uint32_t(byteToUnicode_[b].size());
    previous[end[at]] = at;
    at = end[at];
  }
  struct Pair {
    uint32_t rank, left, right, end;
    bool operator>(const Pair &o) const { return std::tie(rank, left) > std::tie(o.rank, o.left); }
  };
  std::priority_queue<Pair, std::vector<Pair>, std::greater<>> pairs;
  auto add = [&](uint32_t left) {
    const uint32_t right = end[left];
    if (right == size) return;
    auto it = mergeRank_.find(mapped.substr(left, right - left) + " " + mapped.substr(right, end[right] - right));
    if (it != mergeRank_.end()) pairs.push({it->second, left, right, end[right]});
  };
  for (uint32_t k = 0; k < size; k = end[k]) add(k);
  while (!pairs.empty()) {
    const Pair p = pairs.top();
    pairs.pop();
    if (end[p.left] != p.right || end[p.right] != p.end) continue; // a merge has changed one of its parts
    end[p.left] = p.end;
    end[p.right] = 0;
    previous[p.end] = p.left;
    add(p.left);
    if (p.left > 0) add(previous[p.left]);
  }
  for (uint32_t k = 0; k < size; k = end[k]) out.push_back(id(mapped.substr(k, end[k] - k)));
}

std::vector<uint32_t> Tokenizer::encode(const std::string &text) const { return encode(text, specials_); }

std::vector<uint32_t> Tokenizer::encodeMessage(const std::string &text) const { return encode(text, messageSpecials_); }

std::vector<uint32_t> Tokenizer::encode(const std::string &text, const std::vector<std::string> &specials) const {
  std::vector<uint32_t> out;
  size_t i = 0, segment = 0;
  auto flush = [&](size_t end) {
    if (end > segment)
      for (auto &w : preTokenize(text.substr(segment, end - segment))) encodeWord(w, out);
  };
  while (i < text.size()) {
    const std::string *hit = nullptr;
    if (text[i] == '<')
      for (auto &s : specials)
        if (text.compare(i, s.size(), s) == 0) { hit = &s; break; }
    if (!hit) { ++i; continue; }
    flush(i);
    out.push_back(id(*hit));
    i += hit->size();
    segment = i;
  }
  flush(text.size());
  return out;
}

void appendTurn(const Tokenizer &tok, const std::string &role, const std::string &text, std::vector<uint32_t> &out) {
  std::string msg;
  msg.reserve(role.size() + 1 + text.size());
  msg.append(role);
  msg.push_back('\n');
  msg.append(text);
  for (const auto &part : {tok.encode("<|im_start|>"), tok.encodeMessage(msg), tok.encode("<|im_end|>\n")})
    out.insert(out.end(), part.begin(), part.end());
}

std::vector<uint32_t> chatTokens(const Tokenizer &tok, const std::string &text) {
  std::vector<uint32_t> out;
  appendTurn(tok, "system", "Reasoning effort is set to off.", out);
  appendTurn(tok, "user", text, out);
  const auto reply = tok.encode("<|im_start|>assistant\n<think></think>");
  out.insert(out.end(), reply.begin(), reply.end());
  return out;
}

} // namespace q4e
