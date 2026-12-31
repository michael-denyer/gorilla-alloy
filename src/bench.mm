#include "bench.hpp"

#include "json.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>

namespace q4e {

namespace {

struct Prompt {
  std::string category, text;
};

// Just enough JSON to read prompts.json: strings with their escapes, and the
// structure around them skipped or walked.
class JsonReader {
public:
  explicit JsonReader(std::string text) : s_(std::move(text)) {}

  std::vector<Prompt> shortPrompts() {
    std::vector<Prompt> out;
    expect('{');
    for (bool more = !peek('}'); more; more = comma('}')) {
      const std::string key = string();
      expect(':');
      if (key != "short") {
        skip();
        continue;
      }
      expect('[');
      for (bool item = !peek(']'); item; item = comma(']')) {
        Prompt p;
        expect('{');
        for (bool field = !peek('}'); field; field = comma('}')) {
          const std::string name = string();
          expect(':');
          if (name == "category")
            p.category = string();
          else if (name == "text")
            p.text = string();
          else
            skip();
        }
        out.push_back(p);
      }
    }
    return out;
  }

private:
  void ws() {
    while (i_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[i_]))) ++i_;
  }
  bool peek(char c) {
    ws();
    if (i_ < s_.size() && s_[i_] == c) {
      ++i_;
      return true;
    }
    return false;
  }
  void expect(char c) {
    if (!peek(c)) throw std::runtime_error(std::string("prompts.json: expected '") + c + "'");
  }
  // After an item: true at a comma, false at the closing bracket.
  bool comma(char close) {
    if (peek(',')) return true;
    expect(close);
    return false;
  }
  void utf8(uint32_t cp, std::string &out) {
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
  uint32_t hex4() {
    if (i_ + 4 > s_.size()) throw std::runtime_error("prompts.json: short \\u escape");
    const uint32_t v = uint32_t(std::stoul(s_.substr(i_, 4), nullptr, 16));
    i_ += 4;
    return v;
  }
  std::string string() {
    expect('"');
    std::string out;
    while (i_ < s_.size() && s_[i_] != '"') {
      const char c = s_[i_++];
      if (c != '\\') {
        out += c;
        continue;
      }
      const char e = s_.at(i_++);
      switch (e) {
      case 'n': out += '\n'; break;
      case 't': out += '\t'; break;
      case 'r': out += '\r'; break;
      case 'b': out += '\b'; break;
      case 'f': out += '\f'; break;
      case 'u': {
        uint32_t cp = hex4();
        if (cp >= 0xD800 && cp < 0xDC00 && s_.compare(i_, 2, "\\u") == 0) {
          i_ += 2;
          cp = 0x10000 + ((cp - 0xD800) << 10) + (hex4() - 0xDC00);
        }
        utf8(cp, out);
        break;
      }
      default: out += e;
      }
    }
    expect('"');
    return out;
  }
  void skip() {
    ws();
    const char c = s_.at(i_);
    if (c == '"') {
      string();
    } else if (c == '{' || c == '[') {
      const char close = c == '{' ? '}' : ']';
      ++i_;
      for (bool more = !peek(close); more; more = comma(close)) {
        if (c == '{') {
          string();
          expect(':');
        }
        skip();
      }
    } else {
      while (i_ < s_.size() && s_[i_] != ',' && s_[i_] != '}' && s_[i_] != ']') ++i_;
    }
  }
  std::string s_;
  size_t i_ = 0;
};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

std::string nonce(std::mt19937_64 &rng) {
  char buf[13];
  std::snprintf(buf, sizeof buf, "%012llx", static_cast<unsigned long long>(rng() & 0xFFFFFFFFFFFFull));
  return buf;
}

struct Result {
  std::string category;
  uint32_t round;
  GenerationStats st;
  double decodeTps, prefillTps;
};

// "median (min-max)" of each round's mean of pick over the rows of that round.
template <class F> std::string perRound(const std::vector<Result> &rows, uint32_t rounds, F pick, int digits) {
  std::vector<double> means;
  for (uint32_t r = 0; r < rounds; ++r) {
    double sum = 0;
    uint32_t n = 0;
    for (const Result &x : rows)
      if (x.round == r) sum += pick(x), ++n;
    if (n) means.push_back(sum / n);
  }
  if (means.empty()) return "-";
  char buf[96];
  std::snprintf(buf, sizeof buf, "%.*f (%.*f-%.*f)", digits, median(means), digits,
                *std::min_element(means.begin(), means.end()), digits, *std::max_element(means.begin(), means.end()));
  return buf;
}

} // namespace

int runBench(Engine &target, DraftModel &draft, const BenchOptions &options) {
  std::ifstream in(options.prompts);
  if (!in) throw std::runtime_error("cannot read " + options.prompts);
  std::stringstream text;
  text << in.rdbuf();
  const std::vector<Prompt> prompts = JsonReader(text.str()).shortPrompts();
  if (prompts.empty()) throw std::runtime_error("no short prompts in " + options.prompts);
  Tokenizer tok(target.model());
  Speculator spec(target, draft);
  const uint64_t nonceSeed = options.nonceSeed ? *options.nonceSeed : uint64_t(std::random_device{}());
  std::mt19937_64 rng(nonceSeed);
  std::printf("nonce seed %llu\n", static_cast<unsigned long long>(nonceSeed));
  FILE *out = options.out.empty() ? nullptr : std::fopen(options.out.c_str(), "w");
  if (!options.out.empty() && !out) throw std::runtime_error("cannot write " + options.out);
  const auto none = [](uint32_t) { return true; };

  const auto warm =
      spec.generate(chatTokens(tok, "[run " + nonce(rng) + "] " + prompts[0].text), 16, options.policy, none,
                    options.sampling);
  std::printf("warm-up: %u tokens, TTFT %.3f s (not counted)\n", warm.generated, warm.ttft);

  std::vector<Result> results;
  for (uint32_t round = 0; round < options.rounds; ++round) {
    for (size_t pIdx = 0; pIdx < prompts.size(); ++pIdx) {
      const Prompt &p = prompts[pIdx];
      const auto ids = chatTokens(tok, "[run " + nonce(rng) + "] " + p.text);
      SamplingParams sp = options.sampling;
      if (!sp.isGreedy()) sp.seed = SamplingRng::deriveSeed(options.sampling.seed, round, uint64_t(pIdx));
      const GenerationStats st = spec.generate(ids, options.maxTokens, options.policy, none, sp);
      const uint32_t decodeTokens = st.generated - st.firstEmission;
      const double decodeTps = st.decode > 0 && decodeTokens ? decodeTokens / st.decode : 0;
      const double prefillTps = st.ttft > 0 ? st.promptTokens / st.ttft : 0;
      results.push_back({p.category, round, st, decodeTps, prefillTps});
      const double perCycle = st.cycles ? 1e3 / st.cycles : 0;
      std::printf("round %u %-6s prompt %3u  tokens %3u%s  TTFT %6.1f ms  prefill %6.0f tok/s  decode %6.1f tok/s  "
                  "%3u cycles, %4.2f accepted a cycle, %u of %u drafts accepted; a cycle %.2f ms draft, %.3f ms "
                  "tree, %.2f ms verify (%.2f GPU)",
                  round, p.category.c_str(), st.promptTokens, st.generated, st.stopped ? " (stop)" : "       ",
                  st.ttft * 1e3, prefillTps, decodeTps, st.cycles, st.cycles ? double(st.accepted) / st.cycles : 0.0,
                  st.accepted, st.drafted, st.draftTime * perCycle, st.buildTime * perCycle,
                  st.verifyTime * perCycle, st.verifyGpuTime * perCycle);
      if (options.policy.cost.adaptive && options.policy.onlineCost && st.onlineCostRejected)
        std::printf(" [%u cost samples rejected]", st.onlineCostRejected);
      std::printf("\n");
      std::fflush(stdout);
      if (out)
        std::fprintf(out,
                     "{\"round\": %u, \"nonce_seed\": %llu, \"category\": %s, \"prompt_tokens\": %u, \"completion_tokens\": %u, "
                     "\"finish_reason\": \"%s\", \"ttft_s\": %.6f, \"prefill_tps\": %.3f, \"decode_tps\": %.3f, "
                     "\"decode_s\": %.6f, \"cycles\": %u, \"draft_n\": %u, \"draft_accepted\": %u, "
                     "\"draft_s\": %.6f, \"tree_s\": %.6f, \"verify_s\": %.6f, \"verify_gpu_s\": %.6f}\n",
                     round, static_cast<unsigned long long>(nonceSeed), jsonEscape(p.category).c_str(), st.promptTokens,
                     st.generated, st.stopped ? "stop" : "length", st.ttft,
                     prefillTps, decodeTps, st.decode, st.cycles, st.drafted, st.accepted, st.draftTime, st.buildTime,
                     st.verifyTime, st.verifyGpuTime);
    }
  }
  if (out) std::fclose(out);

  const uint32_t R = options.rounds;
  std::printf("\n%u rounds of %zu short prompts, max_tokens %u, %s, lookup up to %u rows\n", R,
              prompts.size(), options.maxTokens,
              options.policy.rows ? ("tree of " + std::to_string(options.policy.rows) + " draft rows").c_str()
                                  : "chain of 7 draft rows",
              options.policy.lookupRows);
  std::printf("decode, all short prompts: %s tok/s (median over rounds of each round's mean)\n",
              perRound(results, R, [](const Result &x) { return x.decodeTps; }, 1).c_str());
  std::printf("prefill: %s tok/s\n", perRound(results, R, [](const Result &x) { return x.prefillTps; }, 0).c_str());
  std::printf("TTFT: %s ms\n", perRound(results, R, [](const Result &x) { return x.st.ttft * 1e3; }, 1).c_str());
  std::map<std::string, std::vector<const Result *>> byCategory;
  for (const Result &x : results) byCategory[x.category].push_back(&x);
  std::printf("\n%-6s %-22s %12s %12s %12s %10s %10s\n", "", "decode tok/s", "accepted/cyc", "tokens/cyc",
              "accept rate", "draft ms", "verify ms");
  uint64_t cycles = 0, drafted = 0, accepted = 0, tokens = 0;
  double draftTime = 0, verifyTime = 0;
  for (const Prompt &p : prompts) {
    const auto category = byCategory.extract(p.category); // several prompts can share one
    if (category.empty()) continue;
    std::vector<Result> mine;
    uint64_t c = 0, d = 0, a = 0, t = 0;
    double dt = 0, vt = 0;
    for (const Result *x : category.mapped()) {
      mine.push_back(*x);
      c += x->st.cycles, d += x->st.drafted, a += x->st.accepted, t += x->st.generated - x->st.firstEmission;
      dt += x->st.draftTime, vt += x->st.verifyTime;
    }
    cycles += c, drafted += d, accepted += a, tokens += t, draftTime += dt, verifyTime += vt;
    std::printf("%-6s %-22s %12.2f %12.2f %11.1f%% %10.2f %10.2f\n", p.category.c_str(),
                perRound(mine, R, [](const Result &x) { return x.decodeTps; }, 1).c_str(), c ? double(a) / c : 0.0,
                c ? double(t) / c : 0.0, d ? 100.0 * a / d : 0.0, c ? 1e3 * dt / c : 0.0, c ? 1e3 * vt / c : 0.0);
  }
  std::printf("%-6s %-22s %12.2f %12.2f %11.1f%% %10.2f %10.2f\n", "all", "", cycles ? double(accepted) / cycles : 0.0,
              cycles ? double(tokens) / cycles : 0.0, drafted ? 100.0 * accepted / drafted : 0.0,
              cycles ? 1e3 * draftTime / cycles : 0.0, cycles ? 1e3 * verifyTime / cycles : 0.0);
  return 0;
}

} // namespace q4e
