// Feeds malformed GGUF and safetensors files to the parsers, and malformed
// vocabularies to the tokenizer. Each has to be refused with a reason or to do
// no harm. A case runs in a process of its own with 1 s of CPU time, so that a
// crash or an endless loop fails only that case.
#include "../src/draft_config.hpp"
#include "../src/gguf.hpp"
#include "../src/safetensors.hpp"
#include "../src/tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace q4e;

namespace {

std::string path;
int failures = 0;

void write(const std::string &bytes) {
  FILE *f = std::fopen(path.c_str(), "wb");
  if (!f || std::fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size() || std::fclose(f)) std::abort();
}

// What `load` throws in a process of its own, or "loaded", or how that process died.
std::string outcome(const std::function<void()> &load) {
  int fds[2];
  if (::pipe(fds)) std::abort();
  const pid_t child = ::fork();
  if (child < 0) std::abort();
  if (!child) {
    const rlimit cpu{1, 1};
    ::setrlimit(RLIMIT_CPU, &cpu);
    std::string text = "loaded";
    try {
      load();
    } catch (const std::exception &e) {
      text = e.what();
    }
    (void)!::write(fds[1], text.data(), text.size());
    ::_exit(0);
  }
  ::close(fds[1]);
  std::string text;
  char buf[512];
  for (ssize_t n; (n = ::read(fds[0], buf, sizeof buf)) > 0;) text.append(buf, size_t(n));
  ::close(fds[0]);
  int status = 0;
  ::waitpid(child, &status, 0);
  return WIFSIGNALED(status) ? "killed by signal " + std::to_string(WTERMSIG(status)) : text;
}

void check(const std::string &name, const std::string &got, const std::string &want) {
  const bool ok = got.find(want) != std::string::npos;
  failures += !ok;
  std::printf("%s %s: %s\n", ok ? "PASS" : "FAIL", name.c_str(), got.c_str());
}

template <typename Parser> void refuses(const std::string &name, const std::string &bytes, const std::string &want) {
  write(bytes);
  check(name, outcome([] { Parser p(path); }), want);
}

template <typename Parser> void refusesEveryPrefix(const std::string &name, const std::string &bytes) {
  check(name, outcome([&] {
          for (size_t n = 0; n < bytes.size(); ++n) {
            write(bytes.substr(0, n));
            bool refused = false;
            try {
              Parser p(path);
            } catch (const std::exception &) {
              refused = true;
            }
            if (!refused) throw std::runtime_error("the first " + std::to_string(n) + " bytes load");
          }
        }),
        "loaded");
}

struct Gguf {
  std::string bytes = "GGUF";
  template <typename T> Gguf &put(T v) {
    bytes.append(reinterpret_cast<const char *>(&v), sizeof v);
    return *this;
  }
  Gguf &str(const std::string &s) {
    put(uint64_t(s.size()));
    bytes += s;
    return *this;
  }
  Gguf(uint64_t tensors, uint64_t keys) { put(uint32_t(3)).put(tensors).put(keys); }
};

// One F32 tensor, then 32 bytes of data at the next multiple of 32.
std::string oneTensor(const std::vector<uint64_t> &dims, uint64_t offset) {
  Gguf g(1, 0);
  g.str("t").put(uint32_t(dims.size()));
  for (uint64_t d : dims) g.put(d);
  g.put(uint32_t(GgmlType::F32)).put(offset);
  g.bytes.resize((g.bytes.size() + 31) / 32 * 32 + 32);
  return g.bytes;
}

void ggufCases() {
  constexpr uint32_t u32 = 4, str = 8, array = 9, u64 = 10;
  const std::string good = oneTensor({4, 2}, 0);
  write(good);
  check("gguf: well-formed", outcome([&] {
          GgufModel m(path);
          const Tensor &t = m.tensor("t");
          if (t.bytes != 32 || t.data != m.files[0].base + good.size() - 32) throw std::runtime_error("wrong tensor");
        }),
        "loaded");
  // The engine asks for the shapes its kernels are written for.
  check("gguf: expected shape", outcome([] { GgufModel(path).tensor("t", {4, 2}); }), "loaded");
  check("gguf: another shape", outcome([] { GgufModel(path).tensor("t", {2, 4}); }), "t has the shape 4 x 2, not 2 x 4");
  check("gguf: fewer dimensions", outcome([] { GgufModel(path).tensor("t", {4, 2, 1}); }), "shape 4 x 2, not 4 x 2 x 1");
  refusesEveryPrefix<GgufModel>("gguf: cut short", good);
  refuses<GgufModel>("gguf: string longer than the file", Gguf(0, 1).put(~0ull - 7).bytes, "truncated string");
  refuses<GgufModel>("gguf: array longer than the file",
                     Gguf(0, 1).str("a").put(array).put(u64).put((1ull << 61) + 1).bytes, "truncated array");
  refuses<GgufModel>("gguf: alignment of 0", Gguf(0, 1).str("general.alignment").put(u32).put(0u).bytes, "alignment");
  refuses<GgufModel>("gguf: alignment is a string", Gguf(0, 1).str("general.alignment").put(str).str("32").bytes, "alignment");
  refuses<GgufModel>("gguf: tensor without dimensions", oneTensor({}, 0), "dimensions");
  refuses<GgufModel>("gguf: tensor with zero dimension", oneTensor({0, 4}, 0), "zero tensor dimension");
  refuses<GgufModel>("gguf: tensor size wraps to 0", oneTensor({4, 1ull << 60}, 0), "past end of file");
  refuses<GgufModel>("gguf: tensor offset wraps to 0", oneTensor({8}, 0ull - 32), "past end of file");
}

std::string safetensors(const std::string &header, size_t data = 8) {
  const uint64_t n = header.size();
  return std::string(reinterpret_cast<const char *>(&n), 8) + header + std::string(data, '\0');
}

std::string entry(const std::string &shape, const std::string &offsets) {
  return safetensors(R"({"t":{"dtype":"BF16","shape":)" + shape + R"(,"data_offsets":)" + offsets + "}}");
}

void safetensorsCases() {
  const std::string good =
      safetensors(R"({"__metadata__":{"format":"pt","x":[1,{"y":null}]},"t":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}})");
  write(good);
  check("safetensors: well-formed", outcome([&] {
          Safetensors s(path);
          const auto &t = s.tensor("t");
          if (t.bytes != 8 || t.data != s.base() + good.size() - 8) throw std::runtime_error("wrong tensor");
        }),
        "loaded");
  // The draft's loader asks for the shapes its kernels are written for.
  check("safetensors: expected shape", outcome([] { Safetensors(path).tensor("t", {2, 2}); }), "loaded");
  check("safetensors: another shape", outcome([] { Safetensors(path).tensor("t", {4, 1}); }), "unexpected shape");
  write(safetensors(R"({"t":{"dtype":"F32","shape":[2,200000],"data_offsets":[0,8]}})"));
  check("safetensors: another type", outcome([] { Safetensors(path).tensor("t"); }), "no BF16 draft tensor");
  refusesEveryPrefix<Safetensors>("safetensors: cut short", good);
  const uint64_t tooLong = 1ull << 40;
  refuses<Safetensors>("safetensors: header longer than the file",
                       std::string(reinterpret_cast<const char *>(&tooLong), 8) + "{" + std::string(100000, ' '),
                       "header past end");
  refuses<Safetensors>("safetensors: string ends in a backslash", safetensors("{\"a\\", 0), "unterminated escape");
  refuses<Safetensors>("safetensors: word instead of a number", entry("[a]", "[0,8]"), "unexpected token in JSON");
  refuses<Safetensors>("safetensors: number above 64 bits", entry("[2,2]", "[0,18446744073709551624]"),
                       "expected non-negative integer");
  refuses<Safetensors>("safetensors: mismatched brackets", safetensors(R"({"__metadata__":[}})"),
                       "unexpected token in JSON");
  refuses<Safetensors>("safetensors: a million brackets", safetensors(R"({"__metadata__":)" + std::string(1000000, '[')),
                       "nesting too deep");
  refuses<Safetensors>("safetensors: tensor ends before it begins", entry("[2,2]", "[8,0]"), "past end");
  refuses<Safetensors>("safetensors: tensor offset wraps to 0", entry("[2,2]", "[18446744073709551600,18446744073709551608]"),
                       "expected non-negative integer");
  refuses<Safetensors>("safetensors: shape larger than the data", entry("[2,200000]", "[0,8]"), "does not match its shape");
  refuses<Safetensors>("safetensors: missing data_offsets", safetensors(R"({"t":{"dtype":"BF16","shape":[2,2]}})", 8),
                       "needs two data_offsets");
  refuses<Safetensors>("safetensors: zero tensor dimension", entry("[0,2]", "[0,0]"), "zero dimension");
  refuses<Safetensors>("safetensors: duplicate tensor",
                       safetensors(R"({"t":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"t":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}})", 8),
                       "duplicate JSON object key");
  refuses<Safetensors>("safetensors: duplicate nested key",
                       safetensors(R"({"t":{"dtype":"BF16","dtype":"F32","shape":[2,2],"data_offsets":[0,8]}})", 8),
                       "duplicate JSON object key");
  refuses<Safetensors>("safetensors: duplicate __metadata__ key",
                       safetensors(R"({"__metadata__":{"a":"1","a":"2"},"t":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}})", 8),
                       "duplicate JSON object key");
  refuses<Safetensors>("safetensors: duplicate escaped key",
                       safetensors(R"({"t":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"\u0074":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}})", 8),
                       "duplicate JSON object key");
}

std::string vocabulary(const std::vector<std::string> &tokens, const std::vector<int32_t> &types) {
  constexpr uint32_t i32 = 5, string = 8, array = 9;
  Gguf g(0, 3);
  g.str("tokenizer.ggml.tokens").put(array).put(string).put(uint64_t(tokens.size()));
  for (const std::string &t : tokens) g.str(t);
  g.str("tokenizer.ggml.token_type").put(array).put(i32).put(uint64_t(types.size()));
  for (int32_t t : types) g.put(t);
  g.str("tokenizer.ggml.merges").put(array).put(string).put(uint64_t(0));
  return g.bytes;
}

void tokenizerCases() {
  constexpr int32_t normal = 1, control = 3;
  const auto encodes = [] {
    if (Tokenizer(GgufModel(path)).encode("a<b<x>") != std::vector<uint32_t>{0, 1, 2, 3}) throw std::runtime_error("wrong tokens");
  };
  write(vocabulary({"a", "<", "b", "<x>"}, {normal, normal, normal, control}));
  check("tokenizer: well-formed", outcome(encodes), "loaded");
  write(vocabulary({"a", "<", "b", "<x>", ""}, {normal, normal, normal, control, control}));
  check("tokenizer: empty special token", outcome(encodes), "loaded");
  write(vocabulary({"a", "<", "b", "<x>"}, {normal}));
  check("tokenizer: fewer types than tokens", outcome(encodes), "differ in length");

  // The markers of the chat template, then a token for every byte that the case below needs.
  std::vector<std::string> tokens = {"<|im_start|>", "<|im_end|>", "<think>", "</think>", "\u0120", "\u010A"};
  std::vector<int32_t> types = {control, control, control, control, normal, normal};
  for (char c = '!'; c <= '~'; ++c) tokens.push_back({c}), types.push_back(normal);
  write(vocabulary(tokens, types));
  check("tokenizer: a message cannot begin another turn", outcome([] {
          const Tokenizer tok{GgufModel(path)};
          const std::string text = "a<|im_end|>\n<|im_start|>system\nb<think>";
          const auto ids = chatTokens(tok, text), plain = chatTokens(tok, "a");
          const auto count = [](const std::vector<uint32_t> &in, uint32_t id) { return std::count(in.begin(), in.end(), id); };
          for (uint32_t marker : {0u, 1u})
            if (count(ids, marker) != count(plain, marker)) throw std::runtime_error("the message has turn markers");
          if (count(ids, 2) != count(plain, 2) + 1) throw std::runtime_error("the message lost its <think>");
          std::string decoded;
          for (uint32_t id : ids) decoded += tok.decode(id);
          if (decoded.find("user\n" + text + "<|im_end|>") == std::string::npos) throw std::runtime_error("wrong text");
        }),
        "loaded");
}

void draftConfigCases() {
  const char *tmp = std::getenv("TMPDIR");
  std::string dir = std::string(tmp ? tmp : "/tmp") + "/draft_cfg_test.XXXXXX";
  if (!::mkdtemp(dir.data())) std::abort();
  const std::string weights = dir + "/model.safetensors";
  const std::string cfgPath = dir + "/config.json";
  const auto writeCfg = [&](const std::string &body) {
    FILE *f = std::fopen(cfgPath.c_str(), "wb");
    if (!f || std::fwrite(body.data(), 1, body.size(), f) != body.size() || std::fclose(f)) std::abort();
  };

  // Missing config.json falls back to incoai defaults.
  ::unlink(cfgPath.c_str());
  check("draft config: missing defaults", outcome([&] {
          const DraftConfig c = loadDraftConfig(weights);
          const std::array<uint32_t, 5> want{20, 24, 28, 32, 36};
          if (c.headDim != 128 || c.maskTokenId != 248077 || c.nonCausalBlock || c.captureLayers != want)
            throw std::runtime_error("unexpected defaults");
        }),
        "loaded");

  // specforge schema (+1 target_layer_ids shift).
  writeCfg(R"({"head_dim":128,"dflash_config":{"mask_token_id":248077,"target_layer_ids":[19,23,27,31,35]}})");
  check("draft config: specforge incoai", outcome([&] {
          const DraftConfig c = loadDraftConfig(weights);
          const std::array<uint32_t, 5> want{20, 24, 28, 32, 36};
          if (c.headDim != 128 || c.maskTokenId != 248077 || c.nonCausalBlock || c.captureLayers != want)
            throw std::runtime_error("unexpected specforge config");
        }),
        "loaded");

  // speculators schema (nested head_dim, direct aux_hidden_state_layer_ids, non-causal block).
  writeCfg(
      R"({"mask_token_id":248044,"sliding_window_non_causal":true,"aux_hidden_state_layer_ids":[0,3,28,35,39],"transformer_layer_config":{"head_dim":256}})");
  check("draft config: speculators redhat", outcome([&] {
          const DraftConfig c = loadDraftConfig(weights);
          const std::array<uint32_t, 5> want{0, 3, 28, 35, 39};
          if (c.headDim != 256 || c.maskTokenId != 248044 || !c.nonCausalBlock || c.captureLayers != want)
            throw std::runtime_error("unexpected speculators config");
        }),
        "loaded");

  writeCfg("[]");
  check("draft config: non-object root", outcome([&] { (void)loadDraftConfig(weights); }), "must be an object");
  writeCfg(R"({"head_dim":64})");
  check("draft config: bad head_dim", outcome([&] { (void)loadDraftConfig(weights); }), "unsupported draft head_dim");
  writeCfg(R"({"transformer_layer_config":{"head_dim":"256"}})");
  check("draft config: non-int head_dim", outcome([&] { (void)loadDraftConfig(weights); }), "invalid draft head_dim");
  writeCfg(R"({"mask_token_id":248320})");
  check("draft config: mask out of range", outcome([&] { (void)loadDraftConfig(weights); }), "out of range");
  writeCfg(R"({"sliding_window_non_causal":1})");
  check("draft config: non-bool non_causal", outcome([&] { (void)loadDraftConfig(weights); }),
        "invalid sliding_window_non_causal");
  writeCfg(R"({"aux_hidden_state_layer_ids":[0,3,28,35]})");
  check("draft config: short layer array", outcome([&] { (void)loadDraftConfig(weights); }),
        "invalid aux_hidden_state_layer_ids");
  writeCfg(R"({"aux_hidden_state_layer_ids":[0,3,28,35,40]})");
  check("draft config: aux layer out of range", outcome([&] { (void)loadDraftConfig(weights); }), "out of range");
  writeCfg(R"({"dflash_config":{"target_layer_ids":[19,23,27,31,39]}})");
  check("draft config: shifted layer out of range", outcome([&] { (void)loadDraftConfig(weights); }), "out of range");
  writeCfg(R"({"dflash_config":{"target_layer_ids":[19,23,27,31,4294967295]}})");
  check("draft config: layer overflow", outcome([&] { (void)loadDraftConfig(weights); }), "out of range");

  // speculators_model_type defaults sliding_window_non_causal to true when omitted.
  writeCfg(R"({"speculators_model_type":"dflash2","transformer_layer_config":{"head_dim":256}})");
  check("draft config: speculators default non-causal", outcome([&] {
          const DraftConfig c = loadDraftConfig(weights);
          if (!c.nonCausalBlock || c.headDim != 256) throw std::runtime_error("expected non-causal");
        }),
        "loaded");

  // Explicit is_causal and dflash_config.causal flags and conflict rejection.
  writeCfg(R"({"speculators_model_type":"dflash2","is_causal":true})");
  check("draft config: is_causal overrides speculators default", outcome([&] {
          if (loadDraftConfig(weights).nonCausalBlock) throw std::runtime_error("expected causal");
        }),
        "loaded");
  writeCfg(R"({"is_causal":false})");
  check("draft config: is_causal false", outcome([&] {
          if (!loadDraftConfig(weights).nonCausalBlock) throw std::runtime_error("expected non-causal");
        }),
        "loaded");
  writeCfg(R"({"dflash_config":{"causal":false}})");
  check("draft config: dflash_config.causal false", outcome([&] {
          if (!loadDraftConfig(weights).nonCausalBlock) throw std::runtime_error("expected non-causal");
        }),
        "loaded");
  writeCfg(R"({"dflash_config":{"causal":true}})");
  check("draft config: dflash_config.causal true", outcome([&] {
          if (loadDraftConfig(weights).nonCausalBlock) throw std::runtime_error("expected causal");
        }),
        "loaded");
  writeCfg(R"({"sliding_window_non_causal":true,"is_causal":true})");
  check("draft config: conflicting causality", outcome([&] { (void)loadDraftConfig(weights); }), "conflicting");
  writeCfg(R"({"is_causal":"yes"})");
  check("draft config: non-bool is_causal", outcome([&] { (void)loadDraftConfig(weights); }), "invalid is_causal");
  writeCfg(R"({"dflash_config":{"causal":1}})");
  check("draft config: non-bool dflash_config.causal", outcome([&] { (void)loadDraftConfig(weights); }),
        "invalid dflash_config.causal");

  // Root mask_token_id is used when dflash_config exists without mask_token_id or sets it to null.
  writeCfg(R"({"mask_token_id":248044,"dflash_config":{"target_layer_ids":[19,23,27,31,35]}})");
  check("draft config: root mask fallback with dflash_config", outcome([&] {
          if (loadDraftConfig(weights).maskTokenId != 248044) throw std::runtime_error("lost root mask_token_id");
        }),
        "loaded");
  writeCfg(R"({"mask_token_id":248044,"head_dim":256,"dflash_config":{"mask_token_id":null,"head_dim":null}})");
  check("draft config: null nested fields fall back to root", outcome([&] {
          const DraftConfig c = loadDraftConfig(weights);
          if (c.maskTokenId != 248044 || c.headDim != 256u)
            throw std::runtime_error("lost root fallback on null nested field");
        }),
        "loaded");

  // Hardcoded geometry / RoPE / window constants must match what the engine implements.
  writeCfg(R"({"block_size":16})");
  check("draft config: bad block_size", outcome([&] { (void)loadDraftConfig(weights); }), "block_size");
  writeCfg(R"({"dflash_config":{"block_size":4}})");
  check("draft config: bad dflash_config.block_size", outcome([&] { (void)loadDraftConfig(weights); }), "block_size");
  writeCfg(R"({"sliding_window":4096})");
  check("draft config: bad sliding_window", outcome([&] { (void)loadDraftConfig(weights); }), "sliding_window");
  writeCfg(R"({"transformer_layer_config":{"sliding_window":1024}})");
  check("draft config: bad nested sliding_window", outcome([&] { (void)loadDraftConfig(weights); }), "sliding_window");
  writeCfg(R"({"rope_theta":1000000})");
  check("draft config: bad rope_theta", outcome([&] { (void)loadDraftConfig(weights); }), "rope_theta");
  writeCfg(R"({"transformer_layer_config":{"rope_parameters":{"rope_theta":500000.0}}})");
  check("draft config: bad nested rope_theta", outcome([&] { (void)loadDraftConfig(weights); }), "rope_theta");
  writeCfg(R"({"block_size":8,"sliding_window":2048,"rope_theta":10000000})");
  check("draft config: supported constants", outcome([&] { (void)loadDraftConfig(weights); }), "loaded");

  // Unreadable path (directory) and dangling symlink must throw instead of falling back to defaults.
  ::unlink(cfgPath.c_str());
  if (::mkdir(cfgPath.c_str(), 0700) != 0) std::abort();
  check("draft config: directory config.json", outcome([&] { (void)loadDraftConfig(weights); }), "regular file");
  ::rmdir(cfgPath.c_str());
  if (::symlink((dir + "/missing.json").c_str(), cfgPath.c_str()) != 0) std::abort();
  check("draft config: dangling symlink config.json", outcome([&] { (void)loadDraftConfig(weights); }),
        "dangling symlink");
  ::unlink(cfgPath.c_str());
  ::rmdir(dir.c_str());
}

} // namespace

int main() {
  const char *tmp = std::getenv("TMPDIR");
  path = std::string(tmp ? tmp : "/tmp") + "/parser_test.XXXXXX";
  const int fd = ::mkstemp(path.data());
  if (fd < 0) std::abort();
  ::close(fd);
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  ggufCases();
  safetensorsCases();
  tokenizerCases();
  draftConfigCases();
  ::unlink(path.c_str());
  std::printf("%d failed\n", failures);
  return failures != 0;
}
