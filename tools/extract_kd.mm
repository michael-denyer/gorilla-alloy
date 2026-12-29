// Offline KD dataset exporter for gorilla-alloy DFlash2 adaptation.
// Extracts Ora-3.5bpw prefill mixer-mix captures [N, 5, 2048] (BF16 residual streams) and top-K target
// logits (uint32 ids, fp16 values) across documents using Prefill::extract.
//
// Usage:
//   extract_kd GGUF METALLIB --smoke TEXT
//   extract_kd GGUF METALLIB --docs DOCS_TSV --out OUT_DIR [--top-k 32] [--chunk 1024] [--max-tokens 200000]
//
// DOCS_TSV record format: <tag>\t<byte_len>\n<utf8 bytes>\n
// Or binary token record format with --q4td-list LIST_TXT (one <tag>\t<path> per line).
#include "../src/draft.hpp"
#include "../src/engine.hpp"
#include "../src/prefill.hpp"
#include "../src/tokenizer.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace q4e;

namespace {

constexpr uint32_t kW = DraftModel::kCaptureWidth; // 5 * 2048
constexpr uint32_t kV = Engine::kVocab;

inline uint16_t f32ToBf16(float x) {
  uint32_t b;
  std::memcpy(&b, &x, 4);
  b += 0x7FFFu + ((b >> 16) & 1u);
  return uint16_t(b >> 16);
}

inline float bf16ToF32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}

inline uint16_t f32ToF16(float x) {
  _Float16 h = static_cast<_Float16>(x);
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

struct Doc {
  std::string tag;
  std::vector<uint32_t> tokens;
};

std::vector<Doc> loadTextDocs(const std::string &path, const Tokenizer &tok, uint32_t maxSeqLen) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open docs file: " + path);
  std::vector<Doc> docs;
  std::string header;
  while (std::getline(in, header)) {
    if (header.empty()) continue;
    const auto tab = header.find('\t');
    if (tab == std::string::npos) throw std::runtime_error("bad docs header: " + header);
    const std::string tag = header.substr(0, tab);
    const std::string lenStr = header.substr(tab + 1);
    if (lenStr.empty() || lenStr[0] == '-') throw std::runtime_error("bad docs length: " + header);
    size_t lenPos = 0;
    const size_t len = std::stoull(lenStr, &lenPos);
    if (lenPos != lenStr.size()) throw std::runtime_error("bad docs length: " + header);
    std::string text(len, '\0');
    in.read(text.data(), std::streamsize(len));
    if (size_t(in.gcount()) != len || (!in && !in.eof()))
      throw std::runtime_error("truncated docs record for tag: " + tag);
    char nl = 0;
    in.read(&nl, 1);
    if (in.gcount() == 1 && nl != '\n')
      throw std::runtime_error("missing newline after docs record for tag: " + tag);
    if (in.gcount() == 0 && !in.eof())
      throw std::runtime_error("failed reading newline after docs record for tag: " + tag);
    auto ids = tok.encode(text);
    if (ids.size() < 16) continue;
    // Split oversized docs into maxSeqLen windows so GDN/QSA context stays bounded.
    for (size_t i = 0; i < ids.size(); i += maxSeqLen) {
      const size_t n = std::min<size_t>(maxSeqLen, ids.size() - i);
      if (n < 16) break;
      docs.push_back({tag, std::vector<uint32_t>(ids.begin() + i, ids.begin() + i + n)});
    }
  }
  return docs;
}

std::vector<Doc> loadQ4tdList(const std::string &listPath) {
  std::ifstream in(listPath);
  if (!in) throw std::runtime_error("cannot open q4td list: " + listPath);
  std::vector<Doc> docs;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const auto tab = line.find('\t');
    if (tab == std::string::npos)
      throw std::runtime_error("bad q4td list line (expected <tag>\\t<path>): " + line);
    const std::string tag = line.substr(0, tab);
    const std::string path = line.substr(tab + 1);
    if (tag.empty() || path.empty())
      throw std::runtime_error("empty tag or path in q4td list line: " + line);
    std::ifstream tf(path, std::ios::binary);
    if (!tf) throw std::runtime_error("cannot open q4td: " + path);
    uint32_t hdr[3] = {};
    tf.read(reinterpret_cast<char *>(hdr), sizeof hdr);
    if (hdr[0] != 0x44543451 && hdr[0] != 0x45543451) throw std::runtime_error("bad q4td magic: " + path);
    std::vector<uint32_t> toks(hdr[2]);
    tf.read(reinterpret_cast<char *>(toks.data()), std::streamsize(hdr[2]) * 4);
    if (!tf || toks.size() < 16) continue;
    docs.push_back({tag, std::move(toks)});
  }
  return docs;
}

void topKBatch(const uint16_t *logitsBf16, uint32_t rows, uint32_t K, uint32_t *outIds, uint16_t *outVals) {
  dispatch_apply(rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
    const uint16_t *row = logitsBf16 + r * uint64_t(kV);
    // Keep a small sorted array of top K (value desc, id asc).
    std::vector<std::pair<float, uint32_t>> best;
    best.reserve(K + 1);
    float thresh = -INFINITY;
    for (uint32_t i = 0; i < kV; ++i) {
      const float raw = bf16ToF32(row[i]);
      // Map non-finite logits (e.g. NaN) to -INFINITY so lower_bound keeps a strict weak ordering.
      const float v = std::isfinite(raw) ? raw : -INFINITY;
      if (best.size() < K || v > thresh) {
        if (best.size() == K) best.pop_back();
        auto pos = std::lower_bound(best.begin(), best.end(), std::make_pair(v, i),
                                    [](const auto &a, const auto &b) {
                                      return a.first > b.first || (a.first == b.first && a.second < b.second);
                                    });
        best.insert(pos, {v, i});
        if (best.size() == K) thresh = best.back().first;
      }
    }
    uint32_t *dstI = outIds + r * uint64_t(K);
    uint16_t *dstV = outVals + r * uint64_t(K);
    for (uint32_t k = 0; k < K; ++k) {
      dstI[k] = best[k].second;
      dstV[k] = f32ToF16(best[k].first);
    }
  });
}

int runSmoke(Engine &eng, const std::string &text) {
  Tokenizer tok(eng.model());
  auto tokens = chatTokens(tok, text);
  if (tokens.size() > 128) tokens.resize(128);
  const uint32_t N = uint32_t(tokens.size());

  // 1. Reference via Engine::forward (16 rows at a time)
  eng.reset();
  std::vector<uint32_t> refArgmax(N);
  std::vector<float> refCaps(size_t(N) * kW);
  for (uint32_t i = 0; i < N; i += Engine::kMaxRows) {
    const uint32_t r = std::min(Engine::kMaxRows, N - i);
    const auto out = eng.forward(tokens.data() + i, r);
    std::copy(out.begin(), out.end(), refArgmax.begin() + i);
    std::memcpy(refCaps.data() + size_t(i) * kW, eng.s.captures.host, size_t(r) * kW * 4);
    eng.accept(r);
  }

  // 2. Prefill::extract (use small chunks so multi-chunk conv/qsaPending half flips are exercised)
  eng.reset();
  Prefill pf(eng);
  const uint32_t smokeChunk = N > 16u ? 16u : 8u;
  std::vector<uint32_t> extTop1(N);
  std::vector<float> extCaps(size_t(N) * kW);
  pf.extract(
      tokens.data(), N, smokeChunk,
      [&](uint32_t pos0, uint32_t rows, const float *caps) {
        std::memcpy(extCaps.data() + size_t(pos0) * kW, caps, size_t(rows) * kW * 4);
      },
      [&](uint32_t pos0, uint32_t rows, const uint16_t *logitsBf16) {
        std::vector<uint16_t> vals(rows);
        topKBatch(logitsBf16, rows, 1, extTop1.data() + pos0, vals.data());
      });

  uint32_t match = 0;
  double maxRelL2 = 0.0, sumCos = 0.0;
  for (uint32_t i = 0; i < N; ++i) {
    if (refArgmax[i] == extTop1[i]) ++match;
    double dot = 0, n1 = 0, n2 = 0, diff = 0;
    for (uint32_t j = 0; j < kW; ++j) {
      const double a = refCaps[size_t(i) * kW + j], b = extCaps[size_t(i) * kW + j];
      dot += a * b;
      n1 += a * a;
      n2 += b * b;
      diff += (a - b) * (a - b);
    }
    const double rl = std::sqrt(diff / std::max(n1, 1e-12));
    const double cs = dot / std::sqrt(std::max(n1 * n2, 1e-24));
    maxRelL2 = std::max(maxRelL2, rl);
    sumCos += cs;
    if (refArgmax[i] != extTop1[i] || rl > 0.05)
      std::printf("  row %2u: ref=%6u ext=%6u %s cos=%.5f relL2=%.4f\n",
                  i, refArgmax[i], extTop1[i], refArgmax[i] == extTop1[i] ? "==" : "!=", cs, rl);
  }
  // Compare last row against standard Prefill::ingest (which uses Engine::head(1)).
  eng.reset();
  const auto stdLast = pf.ingest(tokens.data(), N, 1024);
  std::printf("standard Prefill::ingest last token: %u (ref=%u, ext=%u)\n",
              stdLast.value_or(999999u), refArgmax[N - 1], extTop1[N - 1]);
  std::printf("extract_kd smoke (%u tokens, chunk=%u): top1 exact match %u/%u (%.2f%%), capture mean cos=%.6f, max relL2=%.4f\n",
              N, smokeChunk, match, N, 100.0 * match / N, sumCos / N, maxRelL2);
  return (stdLast.value_or(999999u) == extTop1[N - 1] && sumCos / N > 0.99 && match * 100 >= N * 85) ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 5) {
    std::fprintf(stderr,
                 "usage: extract_kd GGUF METALLIB --smoke TEXT\n"
                 "       extract_kd GGUF METALLIB --out DIR [--docs TSV] [--q4td-list TXT] "
                 "[--top-k 32] [--chunk 1024] [--max-tokens 200000] [--max-seq 2048]\n");
    return 2;
  }
  try {
    const std::string gguf = argv[1], metallib = argv[2];
    std::string smokeText, outDir, docsPath, q4tdList;
    uint32_t topK = 32, chunk = 1024, maxTokens = 200000, maxSeq = 2048;
    for (int i = 3; i < argc; ++i) {
      const std::string flag = argv[i];
      auto need = [&]() -> std::string {
        if (++i >= argc) throw std::runtime_error("missing value for " + flag);
        return argv[i];
      };
      if (flag == "--smoke")
        smokeText = need();
      else if (flag == "--out")
        outDir = need();
      else if (flag == "--docs")
        docsPath = need();
      else if (flag == "--q4td-list")
        q4tdList = need();
      else if (flag == "--top-k")
        topK = uint32_t(std::stoul(need()));
      else if (flag == "--chunk")
        chunk = uint32_t(std::stoul(need()));
      else if (flag == "--max-tokens")
        maxTokens = uint32_t(std::stoul(need()));
      else if (flag == "--max-seq")
        maxSeq = uint32_t(std::stoul(need()));
      else
        throw std::runtime_error("unknown flag: " + flag);
    }

    if (topK == 0 || topK > kV)
      throw std::runtime_error("--top-k must be in [1, " + std::to_string(kV) + "]");
    if (chunk == 0) throw std::runtime_error("--chunk must be > 0");
    if (maxSeq == 0) throw std::runtime_error("--max-seq must be > 0");

    EngineOptions eo;
    eo.maxContext = std::max<uint32_t>(4096u, maxSeq);
    eo.useCache = true;
    Engine eng(gguf, metallib, eo);
    if (!smokeText.empty()) return runSmoke(eng, smokeText);
    if (outDir.empty() || (docsPath.empty() && q4tdList.empty()))
      throw std::runtime_error("need --out and at least one of --docs / --q4td-list");

    Tokenizer tok(eng.model());
    std::vector<Doc> docs;
    if (!q4tdList.empty()) {
      auto qd = loadQ4tdList(q4tdList);
      docs.insert(docs.end(), qd.begin(), qd.end());
    }
    if (!docsPath.empty()) {
      auto td = loadTextDocs(docsPath, tok, maxSeq);
      docs.insert(docs.end(), td.begin(), td.end());
    }

    std::ofstream fTok(outDir + "/tokens.u32", std::ios::binary);
    std::ofstream fOff(outDir + "/doc_offsets.u64", std::ios::binary);
    std::ofstream fCap(outDir + "/captures.bf16", std::ios::binary);
    std::ofstream fIds(outDir + "/topk_ids.u32", std::ios::binary);
    std::ofstream fVals(outDir + "/topk_vals.f16", std::ios::binary);
    std::ofstream fDocMeta(outDir + "/doc_meta.jsonl");
    if (!fTok || !fOff || !fCap || !fIds || !fVals || !fDocMeta)
      throw std::runtime_error("cannot open output files under " + outDir);

    Prefill pf(eng);
    uint64_t totalTok = 0;
    uint32_t keptDocs = 0;
    fOff.write(reinterpret_cast<const char *>(&totalTok), 8);
    std::vector<uint16_t> capBf16;
    std::vector<uint32_t> batchIds;
    std::vector<uint16_t> batchVals;
    const auto t0 = std::chrono::steady_clock::now();

    for (const auto &d : docs) {
      if (totalTok >= maxTokens) break;
      const uint32_t take = uint32_t(std::min<uint64_t>(d.tokens.size(), maxTokens - totalTok));
      if (take < 16) break;
      eng.reset();
      pf.extract(
          d.tokens.data(), take, chunk,
          [&](uint32_t, uint32_t rows, const float *caps) {
            capBf16.resize(size_t(rows) * kW);
            dispatch_apply(rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
              const float *src = caps + r * kW;
              uint16_t *dst = capBf16.data() + r * kW;
              for (uint32_t j = 0; j < kW; ++j) dst[j] = f32ToBf16(src[j]);
            });
            fCap.write(reinterpret_cast<const char *>(capBf16.data()), std::streamsize(capBf16.size()) * 2);
          },
          [&](uint32_t, uint32_t rows, const uint16_t *logitsBf16) {
            batchIds.resize(size_t(rows) * topK);
            batchVals.resize(size_t(rows) * topK);
            topKBatch(logitsBf16, rows, topK, batchIds.data(), batchVals.data());
            fIds.write(reinterpret_cast<const char *>(batchIds.data()), std::streamsize(batchIds.size()) * 4);
            fVals.write(reinterpret_cast<const char *>(batchVals.data()), std::streamsize(batchVals.size()) * 2);
          });
      fTok.write(reinterpret_cast<const char *>(d.tokens.data()), std::streamsize(take) * 4);
      fDocMeta << "{\"doc_idx\": " << keptDocs << ", \"tag\": \"";
      for (char ch : d.tag) {
        if (ch == '"' || ch == '\\') fDocMeta.put('\\');
        fDocMeta.put(ch == '\n' || ch == '\r' || ch == '\t' ? ' ' : ch);
      }
      fDocMeta << "\", \"start\": " << totalTok << ", \"length\": " << take << "}\n";
      totalTok += take;
      ++keptDocs;
      fOff.write(reinterpret_cast<const char *>(&totalTok), 8);
      if (!fTok || !fOff || !fCap || !fIds || !fVals || !fDocMeta)
        throw std::runtime_error("write failed under " + outDir);
      if (keptDocs % 10 == 0 || totalTok >= maxTokens) {
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("extracted %u docs, %llu tokens (%.0f tok/s)\n", keptDocs, (unsigned long long)totalTok,
                    dt > 0 ? totalTok / dt : 0.0);
        std::fflush(stdout);
      }
    }
    fTok.flush();
    fOff.flush();
    fCap.flush();
    fIds.flush();
    fVals.flush();
    fDocMeta.flush();
    if (!fTok || !fOff || !fCap || !fIds || !fVals || !fDocMeta)
      throw std::runtime_error("flush failed under " + outDir);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    {
      std::ofstream fm(outDir + "/kd_meta.json");
      if (!fm) throw std::runtime_error("cannot open " + outDir + "/kd_meta.json");
      fm << "{\n"
         << "  \"format\": \"q4kd-v1\",\n"
         << "  \"target_model\": \"Qwen4-35B-A3B-Ora-3.5bpw\",\n"
         << "  \"capture_layers\": [20, 24, 28, 32, 36],\n"
         << "  \"capture_width\": " << kW << ",\n"
         << "  \"vocab_size\": " << kV << ",\n"
         << "  \"top_k\": " << topK << ",\n"
         << "  \"num_docs\": " << keptDocs << ",\n"
         << "  \"total_tokens\": " << totalTok << ",\n"
         << "  \"elapsed_s\": " << dt << ",\n"
         << "  \"files\": {\n"
         << "    \"tokens\": \"tokens.u32\",\n"
         << "    \"doc_offsets\": \"doc_offsets.u64\",\n"
         << "    \"doc_meta\": \"doc_meta.jsonl\",\n"
         << "    \"captures\": \"captures.bf16\",\n"
         << "    \"topk_ids\": \"topk_ids.u32\",\n"
         << "    \"topk_vals\": \"topk_vals.f16\"\n"
         << "  }\n"
         << "}\n";
      fm.flush();
      if (!fm) throw std::runtime_error("failed writing " + outDir + "/kd_meta.json");
    }
    std::printf("DONE: %u docs, %llu tokens in %.1f s (%.0f tok/s) -> %s\n", keptDocs,
                (unsigned long long)totalTok, dt, dt > 0 ? totalTok / dt : 0.0, outDir.c_str());
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "extract_kd: %s\n", e.what());
    return 1;
  }
}
