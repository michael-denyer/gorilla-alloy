// gorilla-alloy: command-line entry point.
#include "engine.hpp"
#include "gguf.hpp"
#include "gpu.hpp"
#include "bench.hpp"
#include "draft_ref.hpp"
#include "prefill.hpp"
#include "reference.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach-o/dyld.h>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <vector>

#ifndef GORILLA_ALLOY_VERSION
#define GORILLA_ALLOY_VERSION "0.3.0"
#endif

using namespace q4e;

namespace {

const char *kDefaultGguf =
    "/models--oracomputing--Qwen4-35B-A3B-Ora-GGUF/snapshots/"
    "9ec7eff2ded6ad0ed4b62ed43c0de63f1065e07b/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf";

const char *kDefaultDraft = "/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/"
                            "c5a9152602aa9af9165e518f1df3aa09688217fe/model.safetensors";

// Flags of every command. Empty or 0: not given.
std::string gModel, gDraft, gCacheDir;
uint32_t gMaxContext = 0;
bool gNoCache = false;

// The Hugging Face cache, found as its own tools find it.
std::string hubCache() {
  const auto env = [](const char *name) {
    const char *value = std::getenv(name);
    return std::string(value ? value : "");
  };
  if (const std::string hub = env("HF_HUB_CACHE"); !hub.empty()) return hub;
  if (const std::string hf = env("HF_HOME"); !hf.empty()) return hf + "/hub";
  if (const std::string home = env("HOME"); !home.empty()) return home + "/.cache/huggingface/hub";
  throw std::runtime_error("HOME is not set, so name the model files with --model and --draft");
}

std::string modelPath() { return gModel.empty() ? hubCache() + kDefaultGguf : gModel; }
std::string draftPath() { return gDraft.empty() ? hubCache() + kDefaultDraft : gDraft; }

// All of `text` as a finite number.
template <class T> T number(const std::string &name, const std::string &text) {
  T value{};
  const char *end = text.data() + text.size();
  const auto [stop, error] = std::from_chars(text.data(), end, value);
  if (error != std::errc{} || stop != end) throw std::runtime_error(name + ": not a valid number: " + text);
  if constexpr (std::is_floating_point_v<T>)
    if (!std::isfinite(value)) throw std::runtime_error(name + ": not a valid number: " + text);
  return value;
}

template <class T> T nonNegative(const std::string &name, const std::string &text) {
  const T value = number<T>(name, text);
  if (value < T(0)) throw std::runtime_error(name + ": must not be negative: " + text);
  return value;
}

// 0 when neither the flag nor a variable sets it. A variable that is empty or 0 counts as not set.
uint32_t maxContext() {
  uint32_t length = gMaxContext;
  for (const char *name : {"GORILLA_ALLOY_MAX_CONTEXT", "Q4E_MAX_CONTEXT"})
    if (const char *value = std::getenv(name); value && *value && !length) length = number<uint32_t>(name, value);
  return length;
}

bool zeroOrOne(const std::string &name, const std::string &text) {
  if (text != "0" && text != "1") throw std::runtime_error(name + ": not 0 or 1: " + text);
  return text == "1";
}

// The value of the flag at argv[i]. Moves i to it.
std::string flagValue(int argc, char **argv, int &i) {
  if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
  return argv[++i];
}

std::string metallibPath(const char *argv0) {
  if (const char *env = std::getenv("GORILLA_ALLOY_METALLIB"); env && env[0]) return env;

  std::string exe = argv0 ? argv0 : "";
  uint32_t size = 0;
  if (_NSGetExecutablePath(nullptr, &size) == -1 && size > 0) {
    std::string buf(size, '\0');
    if (_NSGetExecutablePath(buf.data(), &size) == 0) {
      char resolved[PATH_MAX];
      exe = ::realpath(buf.c_str(), resolved) ? std::string(resolved) : std::string(buf.c_str());
    }
  }
  const size_t slash = exe.rfind('/');
  const std::string exeDir = slash == std::string::npos ? std::string(".") : exe.substr(0, slash);
  const std::string candidates[] = {
      exeDir + "/gorilla-alloy.metallib",
      exeDir + "/../share/gorilla-alloy/gorilla-alloy.metallib",
      exeDir + "/../Resources/gorilla-alloy.metallib",
  };
  for (const std::string &p : candidates) {
    if (::access(p.c_str(), R_OK) == 0) return p;
  }
  return candidates[0];
}

int usage() {
  std::fprintf(stderr,
               "usage:\n"
               "  gorilla-alloy tokenize TEXT          print token ids\n"
               "  gorilla-alloy bandwidth [GiB]        measure GPU streaming-read bandwidth\n"
               "  gorilla-alloy greedy TEXT [N] [--temperature T] [--top-k K] [--top-p P] [--min-p M] [--seed S]\n"
               "                             chat prompt, greedy (or sampled if T > 0) decode of N tokens on the GPU\n"
               "  gorilla-alloy ref-greedy TEXT [N]    the same on the slow CPU reference\n"
               "  gorilla-alloy ref-spec TEXT [N]      CPU reference with the DFlash2 draft's chains, reporting acceptance\n"
               "  gorilla-alloy spec TEXT [N] [ROWS] [LOOKUP_ROWS] [--temperature T] [--top-k K] [--top-p P] [--min-p M] [--seed S]\n"
               "                             speculative decode on the GPU, a tree of ROWS draft rows\n"
               "                             (default 7; 0: the selector's chain of 7), up to LOOKUP_ROWS of them the\n"
               "                             lookup chain's (default 15)\n"
               "  gorilla-alloy bench [--rounds N] [--rows R] [--max-tokens M] [--prompts PATH] [--out JSONL]\n"
               "            [--lookup-rows N] [--adaptive-rows 0|1] [--nonce-seed N]\n"
               "            [--temperature T] [--top-k K] [--top-p P] [--min-p M] [--seed S]\n"
               "                             decode, prefill and TTFT over the short prompts in PATH\n"
               "                             (default tools/bench_prompts.json); --nonce-seed N repeats the tag\n"
               "                             before each prompt (unlike --seed, which sets sampling only); with\n"
               "                             --adaptive-rows 1, repeatable counts also need --online-cost 0\n"
               "  gorilla-alloy serve [--host 127.0.0.1] [--port 8123] [--rows R] [--lookup-rows N]\n"
               "            [--cors-origin ORIGIN]\n"
               "                             OpenAI-compatible HTTP/1.1 server; web pages may use it only from\n"
               "                             ORIGIN, such as http://localhost:3000, or '*' for any\n"
               "  Flags of every command:\n"
               "    --model PATH             target GGUF, its first shard (default: in the Hugging Face cache)\n"
               "    --draft PATH             draft safetensors file (default: in the Hugging Face cache)\n"
               "    --max-context N          KV/QSA context length (default 32768; env GORILLA_ALLOY_MAX_CONTEXT)\n"
               "    --cache-dir PATH         repack cache directory (default $HOME/.cache/gorilla-alloy; env GORILLA_ALLOY_CACHE_DIR)\n"
               "    --no-cache               disable persistent repack cache (env GORILLA_ALLOY_NO_CACHE=1)\n"
               "    --                       ends these flags, so that TEXT can be one of them\n"
               "  gorilla-alloy --version            print version\n"
               "  gorilla-alloy --help               print this help\n"
               "  For work on the engine itself:\n"
               "  gorilla-alloy ref-target-dump TEXT N TD\n"
               "                             N tokens of the CPU reference, the draft's inputs and the routed experts, into TD\n"
               "  gorilla-alloy ref-draft-dump TD DL\n"
               "                             the draft's lattice at each generated token of the target dump TD, into DL\n"
               "  gorilla-alloy replay TD DL [ROWS] [LOOKUP_ROWS]\n"
               "                             a verify policy over target and lattice dumps\n"
               "  gorilla-alloy ref-tree-routes TD TREES\n"
               "                             how many experts the rows of a cycle use; tools/spec_replay.py --emit-trees writes TREES\n"
               "  gorilla-alloy ref-draft-eval TEXT [N]\n"
               "                             how often the draft proposes the next tokens of the CPU reference\n"
               "  gorilla-alloy bench [--min-rows N] [--base-cost C] [--row-cost C] [--expert-cost C] [--r16-cost C]\n"
               "                      [--online-cost 0|1]\n"
               "                             with --adaptive-rows 1: the fewest draft rows and the costs that set their\n"
               "                             number, in draft times; --row-cost adds to --expert-cost (use\n"
               "                             --expert-cost 0 --r16-cost 0 for a linear model); --r16-cost needs --rows\n"
               "                             above 7; --base-cost fades each cycle unless --online-cost 0\n");
  return 2;
}

constexpr uint32_t kStopA = 248044, kStopB = 248046;

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

int refGreedy(const std::string &text, int count) {
  GgufModel model(modelPath());
  Tokenizer tok(model);
  ref::Model ref(model);
  const auto prompt = chatTokens(tok, text);
  std::fprintf(stderr, "prompt: %zu tokens\n", prompt.size());
  const auto t0 = Clock::now();
  ref::Vec logits;
  for (uint32_t t : prompt) logits = ref.step(t);
  std::fprintf(stderr, "prefill: %.1f s\n", since(t0));
  const auto t1 = Clock::now();
  for (int i = 0; i < count; ++i) {
    const uint32_t next = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::printf("%s", tok.decode(next).c_str());
    std::fflush(stdout);
    if (next == kStopA || next == kStopB) break;
    logits = ref.step(next);
  }
  std::fprintf(stderr, "\ndecode: %.1f s for %d tokens\n", since(t1), count);
  return 0;
}

// Greedy chain speculation on the CPU. The target runs a row at a time, so a
// verify is the target stepping through the anchor and the drafts until one
// differs from its own pick; nothing needs rolling back.
int refSpec(const std::string &text, int count) {
  GgufModel model(modelPath());
  Tokenizer tok(model);
  ref::Model target(model);
  Safetensors weights(draftPath());
  ref::Draft draft(weights, model);
  const auto prompt = chatTokens(tok, text);
  const auto argmax = [](const ref::Vec &l) { return uint32_t(std::max_element(l.begin(), l.end()) - l.begin()); };
  const auto feed = [&](uint32_t t) {
    const auto logits = target.step(t);
    draft.addContext(uint32_t(target.tokens.size() - 1), target.captures.data());
    return argmax(logits);
  };
  uint32_t anchor = 0;
  for (uint32_t t : prompt) anchor = feed(t);
  int made = 0, cycles = 0, accepted = 0, proposed = 0;
  const auto emit = [&](uint32_t t) {
    std::printf("%s", tok.decode(t).c_str());
    std::fflush(stdout);
    ++made;
    return t == kStopA || t == kStopB;
  };
  while (made < count) {
    if (emit(anchor)) break;
    const auto chain = draft.propose(anchor);
    uint32_t pick = feed(anchor);
    int acc = 0;
    bool stop = false;
    for (uint32_t d : chain) {
      if (d != pick || made >= count) break;
      ++acc;
      if ((stop = emit(d))) break;
      pick = feed(d);
    }
    ++cycles;
    accepted += acc;
    proposed += int(chain.size());
    std::fprintf(stderr, "[cycle %d: %zu proposed, %d accepted]\n", cycles, chain.size(), acc);
    if (stop) break;
    anchor = pick;
  }
  std::fprintf(stderr, "\n%d tokens in %d cycles: %.2f tokens per cycle, %d of %d drafts accepted\n", made, cycles,
               1.0 + double(accepted) / cycles, accepted, proposed);
  return 0;
}

// Writes the target's greedy continuation and its draft captures at every
// position: "Q4TD", prompt length, token count, tokens, then [count - 1][5][2048]
// floats (position i's captures come from stepping token i), then
// [count - 1][40][8] expert ids ("Q4TE" files only).
int refTargetDump(const std::string &text, int count, const char *path) {
  GgufModel model(modelPath());
  Tokenizer tok(model);
  ref::Model target(model);
  std::vector<uint32_t> seq = chatTokens(tok, text);
  const uint32_t promptLen = uint32_t(seq.size());
  std::vector<float> caps;
  std::vector<uint8_t> routes;
  for (size_t i = 0; i < seq.size() && int(seq.size() - promptLen) < count; ++i) {
    const auto logits = target.step(seq[i]);
    caps.insert(caps.end(), target.captures.begin(), target.captures.end());
    routes.insert(routes.end(), target.routes.begin(), target.routes.end());
    if (i + 1 < seq.size()) continue;
    const uint32_t next = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    seq.push_back(next);
    std::printf("%s", tok.decode(next).c_str());
    std::fflush(stdout);
    if (next == 248044 || next == 248046) break;
  }
  std::printf("\n");
  FILE *f = std::fopen(path, "wb");
  if (!f) throw std::runtime_error(std::string("cannot write ") + path);
  const uint32_t header[3] = {0x45543451, promptLen, uint32_t(seq.size())};
  std::fwrite(header, 4, 3, f);
  std::fwrite(seq.data(), 4, seq.size(), f);
  std::fwrite(caps.data(), 4, (seq.size() - 1) * 5 * 2048, f);
  std::fwrite(routes.data(), 1, (seq.size() - 1) * 40 * 8, f);
  std::fclose(f);
  std::fprintf(stderr, "%u prompt tokens, %zu generated\n", promptLen, seq.size() - promptLen);
  return 0;
}

// Routes of real verify rows: for each cycle of a "Q4TR" file (tools/spec_replay.py
// --emit-trees), forks the reference at the anchor, steps every row from its
// parent's state, and counts the distinct experts the rows route to per layer.
int refTreeRoutes(const char *targetPath, const char *treesPath) {
  GgufModel model(modelPath());
  FILE *tf = std::fopen(targetPath, "rb");
  if (!tf) throw std::runtime_error(std::string("cannot open ") + targetPath);
  uint32_t th[3];
  if (std::fread(th, 4, 3, tf) != 3 || (th[0] != 0x44543451 && th[0] != 0x45543451))
    throw std::runtime_error("not a target dump");
  std::vector<uint32_t> tokens(th[2]);
  if (std::fread(tokens.data(), 4, th[2], tf) != th[2]) throw std::runtime_error("short target dump");
  std::fclose(tf);
  FILE *rf = std::fopen(treesPath, "rb");
  if (!rf) throw std::runtime_error(std::string("cannot open ") + treesPath);
  uint32_t rh[2];
  if (std::fread(rh, 4, 2, rf) != 2 || rh[0] != 0x52543451) throw std::runtime_error("not a Q4TR file");
  double expertBytes[40];
  for (uint32_t L = 0; L < 40; ++L) {
    const std::string stem = "blk." + std::to_string(L) + ".ffn_";
    expertBytes[L] = double(model.tensor(stem + "gate_exps.weight").bytes + model.tensor(stem + "up_exps.weight").bytes +
                            model.tensor(stem + "down_exps.weight").bytes) / 256;
  }
  ref::Model base(model);
  uint32_t stepped = 0;
  double unionSum = 0, bytesSum = 0, tokenSum = 0;
  for (uint32_t c = 0; c < rh[1]; ++c) {
    uint32_t ch[3];
    if (std::fread(ch, 4, 3, rf) != 3) throw std::runtime_error("short Q4TR file");
    const uint32_t anchor = ch[0], accepted = ch[1], rows = ch[2];
    std::vector<uint32_t> toks(rows);
    std::vector<int32_t> parents(rows);
    if (std::fread(toks.data(), 4, rows, rf) != rows || std::fread(parents.data(), 4, rows, rf) != rows)
      throw std::runtime_error("short Q4TR file");
    if (anchor > tokens.size()) throw std::runtime_error("a tree of the Q4TR file is past the end of the target dump");
    while (stepped < anchor) base.step(tokens[stepped++]);
    std::vector<int> children(rows, 0);
    for (uint32_t r = 1; r < rows; ++r) {
      if (parents[r] < 0 || uint32_t(parents[r]) >= r) throw std::runtime_error("a row of the Q4TR file has no parent before it");
      ++children[parents[r]];
    }
    std::vector<std::unique_ptr<ref::Model>> state(rows);
    std::vector<std::array<bool, 256>> used(40, std::array<bool, 256>{});
    for (uint32_t r = 0; r < rows; ++r) {
      state[r] = std::make_unique<ref::Model>(r == 0 ? base : *state[parents[r]]);
      state[r]->step(toks[r]);
      for (uint32_t i = 0; i < 40 * 8; ++i) used[i / 8][state[r]->routes[i]] = true;
      if (r > 0 && --children[parents[r]] == 0) state[parents[r]].reset();
      if (children[r] == 0) state[r].reset();
    }
    double experts = 0, bytes = 0;
    for (uint32_t L = 0; L < 40; ++L) {
      const auto n = std::count(used[L].begin(), used[L].end(), true);
      experts += double(n) / 40;
      bytes += double(n) * expertBytes[L];
    }
    unionSum += experts;
    bytesSum += bytes;
    tokenSum += accepted + 1;
    std::printf("cycle %u: anchor %u, %u rows, %u accepted, %.1f experts a layer, %.0f MB of experts\n", c, anchor,
                rows, accepted, experts, bytes / 1e6);
    std::fflush(stdout);
  }
  std::printf("%u cycles: %.1f experts a layer, %.0f MB of experts a cycle, %.0f MB a token (%.2f tokens a cycle)\n",
              rh[1], unionSum / rh[1], bytesSum / rh[1] / 1e6, bytesSum / tokenSum / 1e6, tokenSum / rh[1]);
  std::fclose(rf);
  return 0;
}

// The draft's lattice at every generated anchor of a target dump: "Q4DL",
// prompt length, token count, then per anchor a: a, ids[7][16], logits[7][16],
// edges[7][16][16] (position 0's predecessor row 0 is the anchor; the others
// are zero), the candidates from splash's narrow vocabulary.
int refDraftDump(const char *targetPath, const char *path) {
  FILE *in = std::fopen(targetPath, "rb");
  if (!in) throw std::runtime_error(std::string("cannot read ") + targetPath);
  uint32_t header[3];
  if (std::fread(header, 4, 3, in) != 3 || (header[0] != 0x44543451 && header[0] != 0x45543451)) throw std::runtime_error("not a target dump");
  const uint32_t promptLen = header[1], total = header[2];
  std::vector<uint32_t> seq(total);
  std::vector<float> caps(uint64_t(total - 1) * 5 * 2048);
  if (std::fread(seq.data(), 4, total, in) != total || std::fread(caps.data(), 4, caps.size(), in) != caps.size())
    throw std::runtime_error("short target dump");
  std::fclose(in);
  GgufModel model(modelPath());
  Safetensors weights(draftPath());
  ref::Draft draft(weights, model);
  draft.narrow = true;
  FILE *f = std::fopen(path, "wb");
  if (!f) throw std::runtime_error(std::string("cannot write ") + path);
  const uint32_t out[3] = {0x4C443451, promptLen, total};
  std::fwrite(out, 4, 3, f);
  for (uint32_t a = 0; a + 1 < total; ++a) {
    if (a >= promptLen) {
      draft.propose(seq[a]);
      uint32_t ids[7][16];
      float logits[7][16], edges[7][16][16] = {};
      for (uint32_t p = 0; p < 7; ++p)
        for (uint32_t c = 0; c < 16; ++c) {
          ids[p][c] = draft.top16[p][c];
          logits[p][c] = draft.top16Logits[p][c];
        }
      for (uint32_t p = 0; p < 7; ++p)
        for (uint32_t i = 0; i < (p ? 16u : 1u); ++i)
          for (uint32_t c = 0; c < 16; ++c) edges[p][i][c] = float(draft.edge(p, p ? ids[p - 1][i] : seq[a], ids[p][c]));
      std::fwrite(&a, 4, 1, f);
      std::fwrite(ids, 4, 7 * 16, f);
      std::fwrite(logits, 4, 7 * 16, f);
      std::fwrite(edges, 4, 7 * 16 * 16, f);
      std::fflush(f);
      std::fprintf(stderr, "anchor %u of %u\n", a, total - 2);
    }
    draft.addContext(a, &caps[uint64_t(a) * 5 * 2048]);
  }
  std::fclose(f);
  return 0;
}

// Scores the draft against the target's own greedy continuation: at each
// anchor, the rank of the true next tokens among the draft's top 16, and the
// selector's pick when given the true predecessor.
int refDraftEval(const std::string &text, int count) {
  GgufModel model(modelPath());
  Tokenizer tok(model);
  ref::Model target(model);
  Safetensors weights(draftPath());
  ref::Draft draft(weights, model);
  std::vector<uint32_t> seq = chatTokens(tok, text);
  const size_t promptLen = seq.size();
  std::vector<std::vector<float>> caps;
  for (size_t i = 0; i < seq.size() && int(seq.size() - promptLen) < count; ++i) {
    const auto logits = target.step(seq[i]);
    caps.push_back(target.captures);
    if (i + 1 == seq.size()) {
      const uint32_t next = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
      seq.push_back(next);
      std::printf("%s", tok.decode(next).c_str());
      std::fflush(stdout);
    }
  }
  std::printf("\n");
  int hits[7] = {}, inTop[7] = {}, selHits[7] = {}, evals = 0, chainSum = 0;
  for (size_t a = 0; a + 1 < caps.size() + 1 && a + 8 <= seq.size(); ++a) {
    if (a < promptLen) {
      draft.addContext(uint32_t(a), caps[a].data());
      continue;
    }
    const auto chain = draft.propose(seq[a]);
    ++evals;
    int run = 0;
    while (run < int(chain.size()) && chain[run] == seq[a + 1 + run]) ++run;
    chainSum += run;
    std::fprintf(stderr, "anchor %zu: chain accepts %d;", a, run);
    for (uint32_t p = 0; p < 7; ++p) {
      const uint32_t truth = seq[a + 1 + p], prev = seq[a + p];
      const auto &t16 = draft.top16[p];
      const auto it = std::find(t16.begin(), t16.end(), truth);
      const int rank = it == t16.end() ? -1 : int(it - t16.begin());
      hits[p] += rank == 0;
      inTop[p] += rank >= 0;
      uint32_t best = t16[0];
      double bestScore = -INFINITY;
      for (uint32_t c = 0; c < 16; ++c) {
        const double s = draft.top16Logits[p][c] + draft.edge(p, prev, t16[c]);
        if (s > bestScore) bestScore = s, best = t16[c];
      }
      selHits[p] += best == truth;
      std::fprintf(stderr, " p%u rank %d%s", p, rank, best == truth ? "*" : "");
    }
    std::fprintf(stderr, "\n");
    if (a < caps.size()) draft.addContext(uint32_t(a), caps[a].data());
    else break;
  }
  std::printf("%d anchors; mean chain acceptance %.2f\n", evals, double(chainSum) / evals);
  for (int p = 0; p < 7; ++p)
    std::printf("position %d: draft top-1 %d/%d, in top 16 %d/%d, selector with true predecessor %d/%d\n", p, hits[p],
                evals, inTop[p], evals, selHits[p], evals);
  return 0;
}

// The emitted token ids on stderr, for comparing runs token for token.
void printIds(const std::vector<uint32_t> &ids) {
  std::fprintf(stderr, "ids");
  for (const uint32_t id : ids) std::fprintf(stderr, " %u", id);
  std::fprintf(stderr, "\n");
}

// Row `row` of the last step: its best logit less its second best.
float lead(const Engine &engine, uint32_t row) {
  const auto *l = reinterpret_cast<const float *>(engine.s.logits.host) + size_t(row) * Engine::kVocab;
  float best = -INFINITY, second = -INFINITY;
  for (uint32_t v = 0; v < Engine::kVocab; ++v)
    if (l[v] > best)
      second = best, best = l[v];
    else if (l[v] > second)
      second = l[v];
  return best - second;
}

// Reads the sampling flag at argv[i] with its value. False when another flag is there.
bool samplingFlag(int argc, char **argv, int &i, SamplingParams &sp) {
  const std::string flag = argv[i];
  if (flag == "--temperature")
    sp.temperature = number<float>(flag, flagValue(argc, argv, i));
  else if (flag == "--top-k")
    sp.topK = number<uint32_t>(flag, flagValue(argc, argv, i));
  else if (flag == "--top-p")
    sp.topP = number<float>(flag, flagValue(argc, argv, i));
  else if (flag == "--min-p")
    sp.minP = number<float>(flag, flagValue(argc, argv, i));
  else if (flag == "--seed")
    sp.seed = number<uint64_t>(flag, flagValue(argc, argv, i));
  else
    return false;
  return true;
}

std::runtime_error unexpectedArgument(const std::string &arg) {
  return std::runtime_error("unexpected argument " + arg + " (put the prompt in quotes)");
}

// The arguments from argv[at] on that are not sampling flags, at most `most` of them.
std::vector<std::string> splitSamplingFlags(int argc, char **argv, int at, size_t most, SamplingParams &sp) {
  std::vector<std::string> pos;
  for (int i = at; i < argc; ++i) {
    if (samplingFlag(argc, argv, i, sp)) continue;
    const std::string arg = argv[i];
    if (arg.rfind("--", 0) == 0) throw std::runtime_error("unknown flag " + arg);
    if (pos.size() == most) throw unexpectedArgument(arg);
    pos.push_back(arg);
  }
  sp.validate();
  return pos;
}

int greedy(const char *argv0, const std::string &text, uint32_t count, const SamplingParams &sampling) {
  sampling.validate();
  const bool sampleMode = !sampling.isGreedy();
  EngineOptions eo;
  eo.maxContext = maxContext();
  eo.useCache = !gNoCache;
  eo.cacheDir = gCacheDir;
  Engine engine(modelPath(), metallibPath(argv0), eo);
  std::unique_ptr<Sampler> sampler;
  if (sampleMode) sampler = std::make_unique<Sampler>(engine.gpu());
  SamplingRng rng(sampling.seed);
  Tokenizer tok(engine.model());
  const auto prompt = chatTokens(tok, text);
  engine.reset();
  std::unique_ptr<Prefill> prefill;
  if (prompt.size() >= 33 && Prefill::enabled(engine)) prefill = std::make_unique<Prefill>(engine);
  const auto t0 = Clock::now();
  std::vector<uint32_t> out;
  uint32_t next = 0;
  if (prefill) {
    next = *prefill->ingest(prompt.data(), uint32_t(prompt.size()));
    out.push_back(next);
  } else {
    for (size_t i = 0; i < prompt.size(); i += Engine::kMaxRows) {
      const uint32_t rows = uint32_t(std::min<size_t>(Engine::kMaxRows, prompt.size() - i));
      out = engine.forward(prompt.data() + i, rows);
      engine.accept(rows);
    }
    next = out.back();
  }
  const double ttft = since(t0);
  if (sampleMode) {
    next = sampler->sampleRow(engine.s.logits, uint32_t(out.size() - 1), Engine::kVocab, sampling, rng);
  }
  const auto t1 = Clock::now();
  std::vector<uint32_t> ids; // a stop token ends the output and is not part of it
  std::vector<float> margins{lead(engine, uint32_t(out.size() - 1))}; // the prompt's last row predicts the first token
  while (ids.size() < size_t(count) && next != kStopA && next != kStopB) {
    std::printf("%s", tok.decode(next).c_str());
    std::fflush(stdout);
    ids.push_back(next);
    const auto fwd = engine.forward(&next, 1);
    next = sampleMode ? sampler->sampleRow(engine.s.logits, 0, Engine::kVocab, sampling, rng) : fwd[0];
    engine.accept(1);
    margins.push_back(lead(engine, 0));
  }
  std::fprintf(stderr, "\nprompt %zu tokens, TTFT %.3f s, decode %zu tokens at %.1f tok/s\n", prompt.size(), ttft,
               ids.size(), ids.size() / since(t1));
  printIds(ids);
  std::fprintf(stderr, "margins");
  for (size_t i = 0; i < ids.size(); ++i) std::fprintf(stderr, " %.4f", margins[i]);
  std::fprintf(stderr, "\n");
  return 0;
}

// The default policy with the optional ROWS and LOOKUP_ROWS at args[at] and args[at + 1].
TreePolicy policyArgs(const std::vector<std::string> &args, size_t at) {
  TreePolicy p;
  if (args.size() > at) p.rows = number<uint32_t>("ROWS", args[at]);
  if (args.size() > at + 1) p.lookupRows = number<uint32_t>("LOOKUP_ROWS", args[at + 1]);
  return p;
}

int spec(const char *argv0, const std::string &text, int count, const TreePolicy &policy,
         const SamplingParams &sampling) {
  EngineOptions eo;
  eo.maxContext = maxContext();
  eo.useCache = !gNoCache;
  eo.cacheDir = gCacheDir;
  Engine engine(modelPath(), metallibPath(argv0), eo);
  Safetensors weights(draftPath());
  DraftModel draft(engine.gpu(), weights, engine.model(), engine.embedding.view);
  Speculator speculator(engine, draft);
  Tokenizer tok(engine.model());
  std::vector<uint32_t> ids;
  const GenerationStats st = speculator.generate(
      chatTokens(tok, text), uint32_t(count), policy,
      [&](uint32_t token) {
        std::printf("%s", tok.decode(token).c_str());
        std::fflush(stdout);
        ids.push_back(token);
        return true;
      },
      sampling);
  const uint32_t decodeTokens = st.generated - st.firstEmission;
  std::fprintf(stderr,
               "\nprompt %u tokens, TTFT %.3f s; %u tokens, decode %.1f tok/s; %u cycles, %.2f accepted a cycle, %u "
               "of %u drafts accepted\n",
               st.promptTokens, st.ttft, st.generated, st.decode > 0 ? decodeTokens / st.decode : 0.0, st.cycles,
               st.cycles ? double(st.accepted) / st.cycles : 0.0, st.accepted, st.drafted);
  if (st.cycles)
    std::fprintf(stderr,
                 "a cycle: %.2f ms draft, %.3f ms tree, %.2f ms verify (%.2f GPU); lookup rows in %u cycles, %u tokens "
                 "accepted on them\n",
                 1e3 * st.draftTime / st.cycles, 1e3 * st.buildTime / st.cycles, 1e3 * st.verifyTime / st.cycles,
                 1e3 * st.verifyGpuTime / st.cycles, st.lookupCycles, st.lookupAccepted);
  printIds(ids);
  return 0;
}

int bench(const char *argv0, int argc, char **argv) {
  BenchOptions o;
  for (int i = 0; i < argc; ++i) {
    if (samplingFlag(argc, argv, i, o.sampling)) continue;
    const std::string flag = argv[i];
    const auto value = [&] { return flagValue(argc, argv, i); };
    if (flag == "--rounds")
      o.rounds = number<uint32_t>(flag, value());
    else if (flag == "--rows")
      o.policy.rows = number<uint32_t>(flag, value());
    else if (flag == "--max-tokens")
      o.maxTokens = number<uint32_t>(flag, value());
    else if (flag == "--prompts")
      o.prompts = value();
    else if (flag == "--out")
      o.out = value();
    else if (flag == "--lookup-rows")
      o.policy.lookupRows = number<uint32_t>(flag, value());
    else if (flag == "--nonce-seed")
      o.nonceSeed = number<uint64_t>(flag, value());
    else if (flag == "--adaptive-rows")
      o.policy.cost.adaptive = zeroOrOne(flag, value());
    else if (flag == "--min-rows") {
      const uint32_t v = number<uint32_t>(flag, value());
      if (v >= Engine::kMaxRows)
        throw std::runtime_error("bench: --min-rows must be at most " + std::to_string(Engine::kMaxRows - 1));
      o.policy.cost.minRows = v;
    } else if (flag == "--row-cost")
      o.policy.cost.rowCostRatio = nonNegative<float>(flag, value());
    else if (flag == "--base-cost")
      o.policy.cost.baseCostRatio = nonNegative<float>(flag, value());
    else if (flag == "--expert-cost")
      o.policy.cost.expertCostScale = nonNegative<float>(flag, value());
    else if (flag == "--r16-cost")
      o.policy.cost.r16CostRatio = nonNegative<float>(flag, value());
    else if (flag == "--online-cost")
      o.policy.onlineCost = zeroOrOne(flag, value());
    else
      throw std::runtime_error("bench: unknown flag " + flag);
  }
  o.sampling.validate();
  EngineOptions eo;
  eo.maxContext = maxContext();
  eo.useCache = !gNoCache;
  eo.cacheDir = gCacheDir;
  Engine engine(modelPath(), metallibPath(argv0), eo);
  Safetensors weights(draftPath());
  DraftModel draft(engine.gpu(), weights, engine.model(), engine.embedding.view);
  return runBench(engine, draft, o);
}

int serve(const char *argv0, int argc, char **argv) {
  ServerOptions o;
  o.modelPath = modelPath();
  o.draftPath = draftPath();
  o.metallibPath = metallibPath(argv0);
  o.maxContext = maxContext();
  if (gNoCache) ::setenv("GORILLA_ALLOY_NO_CACHE", "1", 1);
  if (!gCacheDir.empty()) ::setenv("GORILLA_ALLOY_CACHE_DIR", gCacheDir.c_str(), 1);
  for (int i = 0; i < argc; ++i) {
    const std::string flag = argv[i];
    const auto value = [&] { return flagValue(argc, argv, i); };
    if (flag == "--host")
      o.host = value();
    else if (flag == "--port") {
      o.port = number<uint16_t>(flag, value());
      if (!o.port) throw std::runtime_error("serve: --port must be 1 to 65535");
    } else if (flag == "--rows")
      o.policy.rows = number<uint32_t>(flag, value());
    else if (flag == "--lookup-rows")
      o.policy.lookupRows = number<uint32_t>(flag, value());
    else if (flag == "--cors-origin") {
      o.corsOrigin = value();
      if (o.corsOrigin.ends_with('/')) o.corsOrigin.pop_back(); // as copied from an address bar
    } else
      throw std::runtime_error("serve: unknown flag " + flag);
  }
  return runServer(o);
}

// The verify policy over a target dump's greedy tokens and a lattice dump, as
// tools/spec_replay.py replays it, through buildVerify.
int replay(const char *targetPath, const char *latticePath, const TreePolicy &policy) {
  FILE *tf = std::fopen(targetPath, "rb");
  if (!tf) throw std::runtime_error(std::string("cannot open ") + targetPath);
  uint32_t th[3];
  if (std::fread(th, 4, 3, tf) != 3) throw std::runtime_error("short target dump");
  std::vector<uint32_t> tokens(th[2]);
  if (std::fread(tokens.data(), 4, th[2], tf) != th[2]) throw std::runtime_error("short target dump");
  std::fclose(tf);
  FILE *lf = std::fopen(latticePath, "rb");
  if (!lf) throw std::runtime_error(std::string("cannot open ") + latticePath);
  uint32_t lh[3];
  if (std::fread(lh, 4, 3, lf) != 3 || lh[0] != 0x4C443451) throw std::runtime_error("not a lattice dump");
  std::map<uint32_t, DraftModel::Lattice> lattices;
  for (uint32_t a; std::fread(&a, 4, 1, lf) == 1;) {
    DraftModel::Lattice &l = lattices[a];
    if (std::fread(l.ids, 4, 7 * 16, lf) != 7 * 16 || std::fread(l.logits, 4, 7 * 16, lf) != 7 * 16 ||
        std::fread(l.edges, 4, 7 * 16 * 16, lf) != 7 * 16 * 16) {
      lattices.erase(a);
      break;
    }
  }
  std::fclose(lf);
  uint32_t anchor = th[1], cycles = 0, accepted = 0, drafted = 0, lookupCycles = 0, lookupAccepted = 0;
  LookupIndex lookup;
  LookupAcceptance lookupAcc;
  lookup.append(tokens.data(), std::min<size_t>(tokens.size(), size_t(anchor) + 1));
  while (anchor + 1 < tokens.size() && lattices.count(anchor)) {
    const DraftModel::Lattice &lat = lattices[anchor];
    const LookupMatch match = (policy.lookupRows > 0 && policy.rows > 0)
                                  ? lookup.proposals(std::min(policy.lookupRows, policy.rows))
                                  : LookupMatch{};
    const VerifyTree t = buildVerify(lat, tokens[anchor], match, lookupAcc, policy);
    uint32_t row = 0, n = 0;
    for (bool grew = true; grew && anchor + 1 + n < tokens.size();) {
      grew = false;
      for (uint32_t r = row + 1; r < t.tokens.size() && !grew; ++r)
        if (t.parents[r] == int32_t(row) && t.tokens[r] == tokens[anchor + 1 + n]) row = r, ++n, grew = true;
      lookupAccepted += grew && row < t.fromLookup.size() && t.fromLookup[row] != 0;
    }
    std::vector<uint32_t> truth(tokens.begin() + anchor + 1,
                                tokens.begin() + std::min<size_t>(tokens.size(), size_t(anchor) + 1 + n + 1));
    observeLookup(lat, t, match, truth, lookupAcc);
    lookup.append(truth);
    lookupCycles += t.lookupRows > 0;
    ++cycles, accepted += n, drafted += uint32_t(t.tokens.size()) - 1;
    anchor += n + 1;
  }
  std::string name = policy.rows ? "tree of " + std::to_string(policy.rows) + " rows" : "chain of 7";
  if (policy.lookupRows) name += ", lookup up to " + std::to_string(policy.lookupRows);
  std::printf("%s: cycles %u  accepted/cycle %.2f  tokens/cycle %.2f  drafted/cycle %.1f  lookup rows in %u cycles, "
              "%u tokens accepted on them\n",
              name.c_str(), cycles, double(accepted) / cycles, double(accepted + cycles) / cycles,
              double(drafted) / cycles, lookupCycles, lookupAccepted);
  return 0;
}

int tokenize(const std::string &text) {
  GgufModel model(modelPath());
  Tokenizer tok(model);
  const auto ids = tok.encode(text);
  for (size_t i = 0; i < ids.size(); ++i) std::printf(i ? " %u" : "%u", ids[i]);
  std::printf("\n");
  return 0;
}

int bandwidth(const char *argv0, double gib) {
  Gpu gpu(metallibPath(argv0));
  const uint64_t bytes = uint64_t(gib * (1ull << 30)) / 16 * 16;
  BufView src = gpu.alloc(bytes, "probe");
  std::memset(src.host, 1, bytes);
  const uint32_t threads = 1u << 18;
  BufView dst = gpu.alloc(sizeof(float) * threads, "probe-out");
  const uint32_t count = uint32_t(bytes / 16);
  id<MTLComputePipelineState> ps = gpu.pipeline("stream_read");
  std::vector<double> rates;
  for (int run = 0; run < 12; ++run) {
    id<MTLCommandBuffer> cb = [gpu.queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:src.buffer offset:0 atIndex:0];
    [enc setBuffer:dst.buffer offset:0 atIndex:1];
    [enc setBytes:&count length:4 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const double seconds = cb.GPUEndTime - cb.GPUStartTime;
    if (run >= 2) rates.push_back(double(bytes) / seconds / 1e9);
  }
  std::sort(rates.begin(), rates.end());
  std::printf("stream read of %.2f GiB: median %.1f GB/s, range %.1f-%.1f GB/s over %zu runs (GPU timestamps)\n", gib,
              rates[rates.size() / 2], rates.front(), rates.back(), rates.size());
  return 0;
}

// Takes the flags of every command out of the arguments. Stops at `--`.
std::vector<char *> takeGlobalFlags(int argc, char **argv) {
  std::vector<char *> rest;
  if (argc > 0) rest.push_back(argv[0]);
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--") {
      for (int j = i + 1; j < argc; ++j) rest.push_back(argv[j]);
      break;
    }
    const auto value = [&] { return flagValue(argc, argv, i); };
    if (flag == "--model")
      gModel = value();
    else if (flag == "--draft")
      gDraft = value();
    else if (flag == "--max-context") {
      gMaxContext = number<uint32_t>(flag, value());
      if (!gMaxContext) throw std::runtime_error("--max-context must be above 0");
    } else if (flag == "--cache-dir")
      gCacheDir = value();
    else if (flag == "--no-cache")
      gNoCache = true;
    else
      rest.push_back(argv[i]);
  }
  return rest;
}

} // namespace

int main(int argc, char **argv) {
  try {
    std::vector<char *> args = takeGlobalFlags(argc, argv);
    argc = int(args.size());
    argv = args.data();
    if (argc < 2) return usage();
    const std::string cmd = argv[1];
    if (cmd == "--version" || cmd == "-v" || cmd == "version") {
      std::printf("gorilla-alloy %s\n", GORILLA_ALLOY_VERSION);
      return 0;
    }
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      usage();
      return 0;
    }
    if (cmd == "tokenize" && argc >= 3) {
      if (argc > 3) throw unexpectedArgument(argv[3]);
      return tokenize(argv[2]);
    }
    if (cmd == "bandwidth") {
      const double gib = argc >= 3 ? number<double>("GiB", argv[2]) : 2.0;
      if (!(gib > 0.0)) throw std::runtime_error("GiB: must be above 0");
      return bandwidth(argv[0], gib);
    }
    const auto count = [&](int at, int otherwise) {
      if (argc <= at) return otherwise;
      const uint32_t v = number<uint32_t>("N", argv[at]);
      if (v > uint32_t(INT_MAX)) throw std::runtime_error("N: too large: " + std::string(argv[at]));
      return int(v);
    };
    if (cmd == "greedy" && argc >= 3) {
      SamplingParams sp;
      const auto pos = splitSamplingFlags(argc, argv, 3, 1, sp);
      return greedy(argv[0], argv[2], pos.empty() ? 64 : number<uint32_t>("N", pos[0]), sp);
    }
    if (cmd == "spec" && argc >= 3) {
      SamplingParams sp;
      const auto pos = splitSamplingFlags(argc, argv, 3, 3, sp);
      const uint32_t n = pos.empty() ? 128 : number<uint32_t>("N", pos[0]);
      const TreePolicy pol = policyArgs(pos, 1);
      return spec(argv[0], argv[2], n, pol, sp);
    }
    if (cmd == "bench") return bench(argv[0], argc - 2, argv + 2);
    if (cmd == "serve") return serve(argv[0], argc - 2, argv + 2);
    if (cmd == "replay" && argc >= 4) return replay(argv[2], argv[3], policyArgs({argv + 4, argv + argc}, 0));
    if (cmd == "ref-target-dump" && argc >= 5) return refTargetDump(argv[2], count(3, 0), argv[4]);
    if (cmd == "ref-draft-dump" && argc >= 4) return refDraftDump(argv[2], argv[3]);
    if (cmd == "ref-tree-routes" && argc >= 4) return refTreeRoutes(argv[2], argv[3]);
    if (cmd == "ref-draft-eval" && argc >= 3) return refDraftEval(argv[2], count(3, 24));
    if (cmd == "ref-spec" && argc >= 3) return refSpec(argv[2], count(3, 32));
    if (cmd == "ref-greedy" && argc >= 3) return refGreedy(argv[2], count(3, 16));
  } catch (const std::exception &e) {
    std::fprintf(stderr, "gorilla-alloy: %s\n", e.what());
    return 1;
  }
  return usage();
}
