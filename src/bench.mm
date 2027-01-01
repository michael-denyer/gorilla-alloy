#include "bench.hpp"

#include "json.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>

namespace q4e {

namespace {

struct Prompt {
  std::string category, text;
};

// The prompts that a file lists under "short".
std::vector<Prompt> shortPrompts(const std::string &path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  const JsonValue file = parseJson({std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()});
  const JsonValue *list = file.get("short");
  if (!list || !list->isArray() || list->arr.empty()) throw std::runtime_error("no short prompts in " + path);
  std::vector<Prompt> prompts;
  for (const JsonValue &p : list->arr) {
    const JsonValue *category = p.get("category"), *text = p.get("text");
    if (!category || !category->isString() || !text || !text->isString())
      throw std::runtime_error("a prompt in " + path + " has no string category or text");
    prompts.push_back({category->str, text->str});
  }
  return prompts;
}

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
  const std::vector<Prompt> prompts = shortPrompts(options.prompts);
  Tokenizer tok(target.model());
  Speculator spec(target, draft);
  const uint64_t nonceSeed = options.nonceSeed ? *options.nonceSeed : uint64_t(std::random_device{}());
  std::mt19937_64 rng(nonceSeed);
  std::printf("nonce seed %llu\n", static_cast<unsigned long long>(nonceSeed));
  std::unique_ptr<FILE, decltype(&std::fclose)> out(options.out.empty() ? nullptr : std::fopen(options.out.c_str(), "w"),
                                                    &std::fclose);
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
                  "tree, %.2f ms verify (%.2f GPU)\n",
                  round, p.category.c_str(), st.promptTokens, st.generated, st.stopped ? " (stop)" : "       ",
                  st.ttft * 1e3, prefillTps, decodeTps, st.cycles, st.cycles ? double(st.accepted) / st.cycles : 0.0,
                  st.accepted, st.drafted, st.draftTime * perCycle, st.buildTime * perCycle,
                  st.verifyTime * perCycle, st.verifyGpuTime * perCycle);
      std::fflush(stdout);
      if (out) {
        const double safePf = std::isfinite(prefillTps) ? prefillTps : 0.0;
        const double safeDec = std::isfinite(decodeTps) ? decodeTps : 0.0;
        if (std::fprintf(
                out.get(),
                "{\"round\": %u, \"nonce_seed\": %llu, \"category\": %s, \"prompt_tokens\": %u, \"completion_tokens\": %u, "
                "\"finish_reason\": \"%s\", \"ttft_s\": %.6f, \"prefill_tps\": %.3f, \"decode_tps\": %.3f, "
                "\"decode_s\": %.6f, \"cycles\": %u, \"draft_n\": %u, \"draft_accepted\": %u, "
                "\"draft_s\": %.6f, \"tree_s\": %.6f, \"verify_s\": %.6f, \"verify_gpu_s\": %.6f}\n",
                round, static_cast<unsigned long long>(nonceSeed), jsonEscape(p.category).c_str(), st.promptTokens,
                st.generated, st.stopped ? "stop" : "length", st.ttft, safePf, safeDec, st.decode, st.cycles,
                st.drafted, st.accepted, st.draftTime, st.buildTime, st.verifyTime, st.verifyGpuTime) < 0)
          throw std::runtime_error("failed writing " + options.out);
      }
    }
  }
  if (out) {
    if (std::fflush(out.get()) != 0 || std::ferror(out.get()) != 0)
      throw std::runtime_error("failed flushing " + options.out);
    if (std::fclose(out.release()) != 0) throw std::runtime_error("failed closing " + options.out);
  }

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
