// Exports frozen target I/O tables and GPU-captured DFlash2 fine-tuning datasets.
//
// Usage:
//   draft_export io   GGUF OUT_SAFETENSORS
//   draft_export data GGUF METALLIB DRAFT PROMPTS_JSONL OUT_BIN [--max-tokens N] [--max-prompts N]
//
// `io` writes a BF16 safetensors file with:
//   embed_tokens [248320, 2048] BF16 (from token_embd.weight)
//   narrow_head  [96064, 2048]  BF16 (output.weight rows [0..95743] + [248000..248319])
//
// `data` runs greedy decoding on the target GPU engine (Prefill + Speculator verify loop)
// for each line of PROMPTS_JSONL ({"prompt": "..."} or {"text": "..."}) and writes GDEX v1:
//   Header: "GDEX" (4 B), u32 version=1, u32 numSeqs, u32 captureWidth=10240
//   Per seq: u32 promptLen, u32 totalLen, u32 tokenIds[totalLen], u16 capturesBf16[totalLen * 10240]
#include "../src/dequant.hpp"
#include "../src/draft.hpp"
#include "../src/encoder.hpp"
#include "../src/engine.hpp"
#include "../src/gguf.hpp"
#include "../src/json.hpp"
#include "../src/kernel_args.h"
#include "../src/lookup.hpp"
#include "../src/prefill.hpp"
#include "../src/safetensors.hpp"
#include "../src/speculate.hpp"
#include "../src/tokenizer.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q4e;

namespace {

constexpr uint32_t kNarrowLow = 95744;
constexpr uint32_t kNarrowHigh = 248000;
constexpr uint32_t kCaptureWidth = DraftModel::kCaptureWidth;

uint32_t parseUint32(const char *s, const char *name) {
  if (!s || !*s || *s == '-') throw std::runtime_error(std::string("invalid ") + name + ": " + (s ? s : ""));
  char *end = nullptr;
  errno = 0;
  const unsigned long long v = std::strtoull(s, &end, 10);
  if (errno != 0 || !end || *end != '\0' || v > std::numeric_limits<uint32_t>::max())
    throw std::runtime_error(std::string("invalid ") + name + ": " + s);
  return uint32_t(v);
}

// Round-to-nearest-even float32 -> bfloat16 bits.
uint16_t f32ToBf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t((u >> 16) | ((u & 0x007FFFFFu) != 0 ? 0x0040u : 0u));
  const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t((u + bias) >> 16);
}

void appendCapturesBf16(const float *src, uint32_t rows, std::vector<uint16_t> &dst) {
  const size_t n = size_t(rows) * kCaptureWidth;
  const size_t base = dst.size();
  dst.resize(base + n);
  for (size_t i = 0; i < n; ++i) dst[base + i] = f32ToBf16(src[i]);
}

void closeChecked(FILE *f, const std::string &path) {
  if (std::fclose(f) != 0) throw std::runtime_error("close failed for " + path);
}

int exportIo(const std::string &ggufPath, const std::string &outPath) {
  GgufModel model(ggufPath);
  const Tensor &embd = model.tensor("token_embd.weight");
  const Tensor &head = model.tensor("output.weight");
  const uint64_t H = embd.dims[0], V = embd.dims[1];
  if (head.dims[0] != H || head.dims[1] != V) throw std::runtime_error("embed/head shape mismatch");
  if (V <= kNarrowHigh) throw std::runtime_error("unexpected vocabulary size");
  const uint64_t narrowV = kNarrowLow + (V - kNarrowHigh);
  const uint64_t embdBytes = V * H * 2;
  const uint64_t headBytes = narrowV * H * 2;

  std::string header = "{\"embed_tokens\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(V) + "," +
                       std::to_string(H) + "],\"data_offsets\":[0," + std::to_string(embdBytes) + "]}," +
                       "\"narrow_head\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(narrowV) + "," +
                       std::to_string(H) + "],\"data_offsets\":[" + std::to_string(embdBytes) + "," +
                       std::to_string(embdBytes + headBytes) + "]}}";
  // Pad header to 8-byte alignment with spaces.
  while (header.size() % 8 != 0) header.push_back(' ');

  const std::string tmpPath = outPath + ".tmp";
  FILE *f = std::fopen(tmpPath.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot open " + tmpPath);
  const uint64_t hlen = header.size();
  if (std::fwrite(&hlen, 8, 1, f) != 1 || std::fwrite(header.data(), 1, header.size(), f) != header.size()) {
    std::fclose(f);
    std::filesystem::remove(tmpPath);
    throw std::runtime_error("write header failed");
  }

  std::vector<float> rowF(H);
  std::vector<uint16_t> rowB(H);
  auto writeRow = [&](const Tensor &t, uint64_t r) {
    dequantizeRow(t, r, rowF.data());
    for (uint64_t i = 0; i < H; ++i) rowB[i] = f32ToBf16(rowF[i]);
    if (std::fwrite(rowB.data(), 2, H, f) != H) {
      std::fclose(f);
      std::filesystem::remove(tmpPath);
      throw std::runtime_error("write row failed");
    }
  };
  for (uint64_t r = 0; r < V; ++r) writeRow(embd, r);
  for (uint64_t r = 0; r < kNarrowLow; ++r) writeRow(head, r);
  for (uint64_t r = kNarrowHigh; r < V; ++r) writeRow(head, r);
  closeChecked(f, tmpPath);
  std::filesystem::rename(tmpPath, outPath);
  std::printf("wrote %s: embed_tokens [%llu,%llu] + narrow_head [%llu,%llu] BF16 (%.1f MiB)\n", outPath.c_str(),
              static_cast<unsigned long long>(V), static_cast<unsigned long long>(H),
              static_cast<unsigned long long>(narrowV), static_cast<unsigned long long>(H),
              double(8 + hlen + embdBytes + headBytes) / (1024.0 * 1024.0));
  return 0;
}

std::vector<std::string> loadPrompts(const std::string &path, uint32_t maxPrompts) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::vector<std::string> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const JsonValue v = parseJson(line);
    const JsonValue *p = v.get("prompt");
    if (!p) p = v.get("text");
    if (!p || !p->isString()) throw std::runtime_error("expected JSON object with string 'prompt' or 'text'");
    out.push_back(p->str);
    if (maxPrompts > 0 && out.size() >= maxPrompts) break;
  }
  return out;
}

int exportData(const std::string &ggufPath, const std::string &metallibPath, const std::string &draftPath,
               const std::string &promptsPath, const std::string &outPath, uint32_t maxTokens, uint32_t maxPrompts) {
  const std::vector<std::string> prompts = loadPrompts(promptsPath, maxPrompts);
  if (prompts.empty()) throw std::runtime_error("no prompts in " + promptsPath);

  const DraftConfig draftCfg = loadDraftConfig(draftPath, Engine::kLayers, Engine::kVocab);
  if (draftCfg.captureLayers != DraftConfig::kDefaultCaptureLayers)
    throw std::runtime_error("draft_export data only supports capture layers " +
                             formatCaptureLayers(DraftConfig::kDefaultCaptureLayers) + " (got " +
                             formatCaptureLayers(draftCfg.captureLayers) +
                             "); the export format and train_dflash2_mlx.py assume layers 20,24,28,32,36, "
                             "head_dim=128, and mask_token_id=248077");

  EngineOptions eo;
  eo.maxContext = 4096;
  Safetensors draftSt(draftPath);
  Engine eng(ggufPath, metallibPath, eo);
  Tokenizer tok(eng.model());

  // Tokenize and validate every prompt before opening the output file.
  std::vector<std::vector<uint32_t>> tokenized;
  tokenized.reserve(prompts.size());
  for (size_t idx = 0; idx < prompts.size(); ++idx) {
    std::vector<uint32_t> ids = chatTokens(tok, prompts[idx]);
    if (ids.size() + maxTokens + Engine::kMaxRows > eng.maxContext())
      throw std::runtime_error("prompt " + std::to_string(idx) + " too long for maxContext=4096");
    tokenized.push_back(std::move(ids));
  }

  DraftModel draft(eng.gpu(), draftSt, eng.model(), eng.embedding);
  Prefill prefill(eng);
  TreePolicy policy{};

  const std::string tmpPath = outPath + ".tmp";
  FILE *f = std::fopen(tmpPath.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot open " + tmpPath);
  auto failFile = [&](const std::string &msg) -> void {
    std::fclose(f);
    std::filesystem::remove(tmpPath);
    throw std::runtime_error(msg);
  };
  const uint32_t hdr[3] = {1u, 0u, kCaptureWidth};
  if (std::fwrite("GDEX", 1, 4, f) != 4 || std::fwrite(hdr, 4, 3, f) != 3) failFile("write header failed");

  uint64_t totalToks = 0;
  for (size_t idx = 0; idx < tokenized.size(); ++idx) {
    const std::vector<uint32_t> &promptIds = tokenized[idx];
    eng.reset();
    draft.reset();
    LookupIndex lookup;
    lookup.append(promptIds);
    LookupAcceptance lacc;

    std::vector<uint32_t> seqIds = promptIds;
    std::vector<uint16_t> seqCaps;
    seqCaps.reserve(size_t(promptIds.size() + maxTokens) * kCaptureWidth);

    BufView lastCap{};
    uint32_t lastRows = 0;
    auto flushLastCap = [&] {
      if (lastRows > 0) {
        appendCapturesBf16(reinterpret_cast<const float *>(lastCap.host), lastRows, seqCaps);
        lastRows = 0;
      }
      return true;
    };

    const auto first = prefill.ingest(
        promptIds.data(), uint32_t(promptIds.size()), 0,
        [&](Encoder &enc, BufView captures, uint32_t rows) {
          draft.addContext(enc, captures, rows, uint32_t(promptIds.size()) - draft.contextLength() - rows);
          lastCap = captures;
          lastRows = rows;
        },
        0, flushLastCap);
    flushLastCap();
    if (!first) failFile("prefill cancelled unexpectedly");

    uint32_t next = *first;
    uint32_t generated = 0;
    bool done = (maxTokens == 0);
    if (!done) {
      if (isStopToken(next)) {
        done = true;
      } else {
        seqIds.push_back(next);
        lookup.append(next);
        ++generated;
        done = (generated >= maxTokens);
      }
    }

    while (!done && eng.position() + Engine::kMaxRows <= eng.maxContext()) {
      const DraftModel::Lattice lat = draft.propose(next);
      const LookupMatch match = lookup.proposals(std::min(policy.lookupRows, policy.rows));
      const VerifyTree tree = buildVerify(lat, next, match, lacc, policy);
      const uint32_t rows = uint32_t(tree.tokens.size());
      const uint32_t maxAccept = 1 + std::min(rows - 1, maxTokens - generated);

      Encoder verify(eng);
      eng.encode(verify, tree.tokens.data(), rows, tree.parents.data());
      const Encoder::AsyncTicket ticket = verify.commitAsync();
      const DraftModel::VerifyStep step{eng.s.argmax, eng.s.captures, tree.tokens.data(), tree.parents.data(), rows};
      draft.proposeAhead(step, maxAccept);
      ticket.wait();

      const uint32_t *argmax = reinterpret_cast<const uint32_t *>(eng.s.argmax.host);
      std::vector<uint32_t> path(tree.tokens.size());
      path.resize(acceptedPath(uint32_t(path.size()), maxAccept, tree.tokens.data(), tree.parents.data(), argmax,
                               path.data()));
      const uint32_t following = argmax[path.back()];

      // Append captures for every accepted row (aligned with seqIds[len-1] before emitting `following`).
      const float *capHost = reinterpret_cast<const float *>(eng.s.captures.host);
      for (uint32_t r : path) appendCapturesBf16(capHost + size_t(r) * kCaptureWidth, 1, seqCaps);

      eng.accept(path);
      draft.accept(step, path);

      std::vector<uint32_t> emitted;
      emitted.reserve(path.size());
      for (size_t d = 1; d < path.size(); ++d) emitted.push_back(tree.tokens[path[d]]);
      emitted.push_back(next = following);
      for (uint32_t t : emitted) {
        if (done) break;
        if (isStopToken(t)) {
          done = true;
          break;
        }
        seqIds.push_back(t);
        ++generated;
        done = (generated >= maxTokens);
      }
      observeLookup(lat, tree, match, emitted, lacc);
      lookup.append(emitted);
    }
    draft.finish();

    // Trim any trailing token without a capture (the final emitted token wasn't fed back into target yet).
    const uint32_t capRows = uint32_t(seqCaps.size() / kCaptureWidth);
    const uint32_t totalLen = std::min<uint32_t>(uint32_t(seqIds.size()), capRows);
    const uint32_t meta[2] = {uint32_t(promptIds.size()), totalLen};
    if (std::fwrite(meta, 4, 2, f) != 2 || std::fwrite(seqIds.data(), 4, totalLen, f) != totalLen ||
        std::fwrite(seqCaps.data(), 2, size_t(totalLen) * kCaptureWidth, f) != size_t(totalLen) * kCaptureWidth)
      failFile("write sequence failed");
    totalToks += totalLen;
    std::fprintf(stderr, "[%zu/%zu] prompt=%u gen=%u saved=%u\n", idx + 1, tokenized.size(),
                 uint32_t(promptIds.size()), generated, totalLen);
  }
  const uint32_t nSeqs = uint32_t(tokenized.size());
  if (std::fseek(f, 8, SEEK_SET) != 0 || std::fwrite(&nSeqs, 4, 1, f) != 1) failFile("patch header failed");
  closeChecked(f, tmpPath);
  std::filesystem::rename(tmpPath, outPath);
  std::printf("wrote %s: %zu sequences, %llu captured tokens\n", outPath.c_str(), tokenized.size(),
              static_cast<unsigned long long>(totalToks));
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc >= 2 && std::string(argv[1]) == "io" && argc == 4) return exportIo(argv[2], argv[3]);
    if (argc >= 7 && std::string(argv[1]) == "data") {
      uint32_t maxTokens = 256, maxPrompts = 0;
      for (int i = 7; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--max-tokens" && i + 1 < argc)
          maxTokens = parseUint32(argv[++i], "--max-tokens");
        else if (flag == "--max-prompts" && i + 1 < argc)
          maxPrompts = parseUint32(argv[++i], "--max-prompts");
        else
          throw std::runtime_error("unknown flag: " + flag);
      }
      return exportData(argv[2], argv[3], argv[4], argv[5], argv[6], maxTokens, maxPrompts);
    }
    std::fprintf(stderr,
                 "usage:\n"
                 "  draft_export io   GGUF OUT_SAFETENSORS\n"
                 "  draft_export data GGUF METALLIB DRAFT PROMPTS_JSONL OUT_BIN [--max-tokens N] [--max-prompts N]\n");
    return 2;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "draft_export: %s\n", e.what());
    return 1;
  }
}
