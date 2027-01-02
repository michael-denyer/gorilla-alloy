// gorilla-alloy: command-line entry point.
#include "bench.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "gpu.hpp"
#include "kernel_args.h"
#include "prefill.hpp"
#include "ref_commands.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach-o/dyld.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

#ifndef GORILLA_ALLOY_VERSION
#error "GORILLA_ALLOY_VERSION must be defined (build via make)"
#endif

using namespace q4e;

namespace {

const char *kDefaultGguf =
    "/models--oracomputing--Qwen4-35B-A3B-Ora-GGUF/snapshots/"
    "9ec7eff2ded6ad0ed4b62ed43c0de63f1065e07b/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf";

const char *kDefaultDraft = "/models--RedHatAI--Qwen4-35B-A3B-speculator.dflash2/snapshots/"
                            "49ab9ca915c9e1feb7df30313b1c6b3fb42eba4a/model.safetensors";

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

// Flags of every command. Empty or 0: not given.
struct GlobalFlags {
  std::string model, draft, cacheDir;
  uint32_t maxContext = 0;
  bool noCache = false;
  std::vector<char *> rest;

  std::string modelPath() const { return model.empty() ? hubCache() + kDefaultGguf : model; }
  std::string draftPath() const { return draft.empty() ? hubCache() + kDefaultDraft : draft; }

  // 0 when neither the flag nor a variable sets it. A variable that is empty or 0 counts as not set.
  uint32_t resolvedMaxContext() const {
    uint32_t length = maxContext;
    for (const char *name : {"GORILLA_ALLOY_MAX_CONTEXT", "Q4E_MAX_CONTEXT"})
      if (const char *value = std::getenv(name); value && *value && !length) length = number<uint32_t>(name, value);
    return length;
  }

  EngineOptions engineOptions() const {
    EngineOptions options;
    options.maxContext = resolvedMaxContext();
    options.useCache = !noCache;
    options.cacheDir = cacheDir;
    return options;
  }
};

// The value of the flag at argv[i]. Moves i to it.
std::string flagValue(int argc, char **argv, int &i) {
  if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
  return argv[++i];
}

std::string metallibPath(const char *argv0) {
  if (const char *env = std::getenv("GORILLA_ALLOY_METALLIB"); env && env[0]) return env;
  if (const char *env = std::getenv("MAC_ALLOY_METALLIB"); env && env[0]) return env;
  if (const char *env = std::getenv("Q4E_METALLIB"); env && env[0]) return env;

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
               "  gorilla-alloy bandwidth [GiB]        measure GPU streaming-read bandwidth (up to 16 GiB)\n"
               "  gorilla-alloy greedy TEXT [N] [--temperature T] [--top-k K] [--top-p P] [--min-p M] [--seed S]\n"
               "                             chat prompt, greedy (or sampled if T > 0) decode of N tokens on the GPU\n"
               "  gorilla-alloy ref-greedy TEXT [N]    the same on the slow CPU reference\n"
               "  gorilla-alloy ref-spec TEXT [N]      CPU reference with the DFlash2 draft's chains, reporting acceptance\n"
               "  gorilla-alloy spec TEXT [N] [ROWS] [LOOKUP_ROWS] [--temperature T] [--top-k K] [--top-p P] [--min-p M] [--seed S]\n"
               "                             speculative decode on the GPU, a tree of at most ROWS draft rows\n"
               "                             (default 15; 0: the selector's chain of 7), up to LOOKUP_ROWS of them the\n"
               "                             lookup chain's (default 15)\n"
               "  gorilla-alloy bench [--rounds N] [--rows R] [--max-tokens M] [--prompts PATH] [--out JSONL]\n"
               "            [--lookup-rows N] [--nonce-seed N]\n"
               "            [--temperature T] [--top-k K] [--top-p P] [--min-p M] [--seed S]\n"
               "                             decode, prefill and TTFT over the short prompts in PATH\n"
               "                             (default tools/bench_prompts.json); --nonce-seed N repeats the tag\n"
               "                             before each prompt (unlike --seed, which sets sampling only)\n"
               "  gorilla-alloy serve [--host 127.0.0.1] [--port 8123] [--rows R] [--lookup-rows N]\n"
               "            [--cors-origin ORIGIN] [--allowed-host NAME]\n"
               "                             OpenAI-compatible HTTP/1.1 server; web pages may use it only from\n"
               "                             ORIGIN, such as http://localhost:3000, or '*' for any; repeat\n"
               "                             --allowed-host to accept extra Host names (on wildcard binds,\n"
               "                             loopback stays allowed; list any LAN IPs you want accepted)\n"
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
               "                             how often the draft proposes the next tokens of the CPU reference\n");
  return 2;
}

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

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

int greedy(const GlobalFlags &g, const char *argv0, const std::string &text, uint32_t count,
           const SamplingParams &sampling) {
  sampling.validate();
  const bool sampleMode = !sampling.isGreedy();
  Engine engine(g.modelPath(), metallibPath(argv0), g.engineOptions());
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
  while (ids.size() < size_t(count) && !isStopToken(next)) {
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

int spec(const GlobalFlags &g, const char *argv0, const std::string &text, int count, const TreePolicy &policy,
         const SamplingParams &sampling) {
  const EngineOptions eo = g.engineOptions();
  Safetensors weights(g.draftPath());
  Engine engine(g.modelPath(), metallibPath(argv0), eo);
  DraftModel draft(engine.gpu(), weights, engine.model(), engine.embedding);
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

int bench(const GlobalFlags &g, const char *argv0, int argc, char **argv) {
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
    else
      throw std::runtime_error("bench: unknown flag " + flag);
  }
  o.sampling.validate();
  const EngineOptions eo = g.engineOptions();
  Safetensors weights(g.draftPath());
  Engine engine(g.modelPath(), metallibPath(argv0), eo);
  DraftModel draft(engine.gpu(), weights, engine.model(), engine.embedding);
  return runBench(engine, draft, o);
}

int serve(const GlobalFlags &g, const char *argv0, int argc, char **argv) {
  ServerOptions o;
  o.modelPath = g.modelPath();
  o.draftPath = g.draftPath();
  o.metallibPath = metallibPath(argv0);
  o.engine = g.engineOptions();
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
      if (o.corsOrigin.ends_with('/')) o.corsOrigin.pop_back();
    } else if (flag == "--allowed-host") {
      o.allowedHosts.push_back(value());
    } else
      throw std::runtime_error("serve: unknown flag " + flag);
  }
  if (g.draft.empty()) {
    struct stat st {};
    if (::stat(o.draftPath.c_str(), &st) != 0 && errno == ENOENT)
      throw std::runtime_error("cannot open " + o.draftPath);
  }
  return runServer(o);
}

int tokenize(const GlobalFlags &g, const std::string &text) {
  GgufModel model(g.modelPath());
  Tokenizer tok(model);
  const auto ids = tok.encode(text);
  for (size_t i = 0; i < ids.size(); ++i) std::printf(i ? " %u" : "%u", ids[i]);
  std::printf("\n");
  return 0;
}

int bandwidth(const char *argv0, double gib) {
  if (!std::isfinite(gib) || gib <= 0.0 || gib > 16.0)
    throw std::runtime_error("bandwidth size must be between 0 and 16 GiB");
  Gpu gpu(metallibPath(argv0));
  const uint64_t bytes = uint64_t(gib * double(1ull << 30)) / 16 * 16;
  if (bytes < 16) throw std::runtime_error("bandwidth size is too small (must be at least 16 bytes)");
  BufView src = gpu.alloc(bytes, "probe");
  std::memset(src.host, 1, bytes);
  const uint32_t threads = 1u << 18;
  BufView dst = gpu.alloc(sizeof(float) * threads, "probe-out");
  const uint32_t count = uint32_t(bytes / 16);
  id<MTLComputePipelineState> ps = gpu.pipeline("stream_read");
  gpu.ensureResident();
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
    throwIfFailed(cb);
    const double seconds = cb.GPUEndTime - cb.GPUStartTime;
    if (run >= 2 && seconds > 0.0) rates.push_back(double(bytes) / seconds / 1e9);
  }
  if (rates.empty()) throw std::runtime_error("bandwidth: GPU timestamps reported no positive duration");
  std::sort(rates.begin(), rates.end());
  std::printf("stream read of %.2f GiB: median %.1f GB/s, range %.1f-%.1f GB/s over %zu runs (GPU timestamps)\n", gib,
              rates[rates.size() / 2], rates.front(), rates.back(), rates.size());
  return 0;
}

// Takes the flags of every command out of the arguments. Stops at `--`.
GlobalFlags takeGlobalFlags(int argc, char **argv) {
  GlobalFlags g;
  if (argc > 0) g.rest.push_back(argv[0]);
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--") {
      for (int j = i + 1; j < argc; ++j) g.rest.push_back(argv[j]);
      break;
    }
    const auto value = [&] { return flagValue(argc, argv, i); };
    if (flag == "--model")
      g.model = value();
    else if (flag == "--draft")
      g.draft = value();
    else if (flag == "--max-context") {
      g.maxContext = number<uint32_t>(flag, value());
      if (!g.maxContext) throw std::runtime_error("--max-context must be above 0");
    } else if (flag == "--cache-dir")
      g.cacheDir = value();
    else if (flag == "--no-cache")
      g.noCache = true;
    else
      g.rest.push_back(argv[i]);
  }
  return g;
}

} // namespace

int main(int argc, char **argv) {
  try {
    GlobalFlags g = takeGlobalFlags(argc, argv);
    argc = int(g.rest.size());
    argv = g.rest.data();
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
      return tokenize(g, argv[2]);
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
      return greedy(g, argv[0], argv[2], pos.empty() ? 64 : number<uint32_t>("N", pos[0]), sp);
    }
    if (cmd == "spec" && argc >= 3) {
      SamplingParams sp;
      const auto pos = splitSamplingFlags(argc, argv, 3, 3, sp);
      const uint32_t n = pos.empty() ? 128 : number<uint32_t>("N", pos[0]);
      const TreePolicy pol = policyArgs(pos, 1);
      return spec(g, argv[0], argv[2], n, pol, sp);
    }
    if (cmd == "bench") return bench(g, argv[0], argc - 2, argv + 2);
    if (cmd == "serve") return serve(g, argv[0], argc - 2, argv + 2);
    if (cmd == "replay" && argc >= 4) {
      const std::vector<std::string> extra(argv + 4, argv + argc);
      if (extra.size() > 2) throw std::runtime_error("replay takes at most 2 optional tree-policy arguments");
      return replay(argv[2], argv[3], policyArgs(extra, 0));
    }
    if (cmd == "ref-target-dump" && argc >= 5) return refTargetDump(g.modelPath(), argv[2], count(3, 0), argv[4]);
    if (cmd == "ref-draft-dump" && argc >= 4) return refDraftDump(g.modelPath(), g.draftPath(), argv[2], argv[3]);
    if (cmd == "ref-tree-routes" && argc >= 4) return refTreeRoutes(g.modelPath(), argv[2], argv[3]);
    if (cmd == "ref-draft-eval" && argc >= 3) return refDraftEval(g.modelPath(), g.draftPath(), argv[2], count(3, 24));
    if (cmd == "ref-spec" && argc >= 3) return refSpec(g.modelPath(), g.draftPath(), argv[2], count(3, 32));
    if (cmd == "ref-greedy" && argc >= 3) return refGreedy(g.modelPath(), argv[2], count(3, 16));
  } catch (const std::exception &e) {
    std::string msg = e.what();
    if (msg.rfind("cannot open ", 0) == 0 && msg.find(kDefaultDraft) != std::string::npos)
      msg += "\n  download it with: hf download RedHatAI/Qwen4-35B-A3B-speculator.dflash2 model.safetensors "
             "config.json --revision 49ab9ca915c9e1feb7df30313b1c6b3fb42eba4a";
    std::fprintf(stderr, "gorilla-alloy: %s\n", msg.c_str());
    return 1;
  }
  return usage();
}
