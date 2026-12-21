// Checks the GPU draft (src/draft.mm) against the CPU reference's lattices.
// draft_check GGUF METALLIB DRAFT.safetensors TARGET_DUMP DRAFT_DUMP [ANCHORS] [--four-bit] [--dump OUT]
// TARGET_DUMP and DRAFT_DUMP come from `q4e ref-target-dump` and `q4e
// ref-draft-dump`; the GPU builds its context from the same captures and
// proposes at the first ANCHORS generated anchors (default 8). --four-bit
// quantizes the draft (whose lattices then differ from the reference's);
// --dump writes the GPU's lattices at every generated anchor as a "Q4DL"
// file for `q4e replay`.
#include "../src/draft.hpp"
#include "../src/encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q4e;

namespace {
constexpr uint32_t P = DraftModel::kProposals, C = DraftModel::kCandidates, W = DraftModel::kCaptureWidth;

template <class T> void readAll(FILE *f, T *out, size_t n, const char *what) {
  if (std::fread(out, sizeof(T), n, f) != n) throw std::runtime_error(std::string("short read: ") + what);
}
} // namespace

int main(int argc, char **argv) {
  if (argc < 6) {
    std::fprintf(stderr, "usage: draft_check GGUF METALLIB DRAFT TARGET_DUMP DRAFT_DUMP [ANCHORS]\n");
    return 2;
  }
  int count = 8;
  bool fourBit = false;
  const char *dumpPath = nullptr;
  for (int i = 6; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--four-bit")
      fourBit = true;
    else if (a == "--dump" && i + 1 < argc)
      dumpPath = argv[++i];
    else
      count = std::atoi(argv[i]);
  }
  FILE *tf = std::fopen(argv[4], "rb");
  if (!tf) throw std::runtime_error("cannot open target dump");
  uint32_t th[3];
  readAll(tf, th, 3, "target header");
  if (th[0] != 0x44543451 && th[0] != 0x45543451) throw std::runtime_error("not a target dump");
  const uint32_t prompt = th[1], total = th[2];
  std::vector<uint32_t> tokens(total);
  std::vector<float> caps(uint64_t(total - 1) * W);
  readAll(tf, tokens.data(), total, "tokens");
  readAll(tf, caps.data(), caps.size(), "captures");
  std::fclose(tf);

  FILE *df = std::fopen(argv[5], "rb");
  if (!df) throw std::runtime_error("cannot open draft dump");
  uint32_t dh[3];
  readAll(df, dh, 3, "draft header");
  if (dh[0] != 0x4C443451 || dh[1] != prompt || dh[2] != total) throw std::runtime_error("draft dump mismatch");
  std::map<uint32_t, DraftModel::Lattice> ref;
  for (;;) {
    uint32_t a;
    if (std::fread(&a, 4, 1, df) != 1) break;
    DraftModel::Lattice l;
    readAll(df, &l.ids[0][0], P * C, "ids");
    readAll(df, &l.logits[0][0], P * C, "logits");
    readAll(df, &l.edges[0][0][0], P * C * C, "edges");
    ref[a] = l;
  }
  std::fclose(df);

  GgufModel model(argv[1]);
  Gpu gpu(argv[2]);
  Safetensors weights(argv[3]);
  DraftModel draft(gpu, weights, model, fourBit);
  FILE *dump = dumpPath ? std::fopen(dumpPath, "wb") : nullptr;
  if (dumpPath && !dump) throw std::runtime_error("cannot write the lattice dump");
  if (dump) {
    const uint32_t header[3] = {0x4C443451, prompt, total};
    std::fwrite(header, 4, 3, dump);
    count = int(total - prompt);
  }
  BufView capBuf = gpu.alloc(uint64_t(DraftModel::kMaxContextRows) * W * 4, "captures");
  const auto addContext = [&](uint32_t from, uint32_t rows) {
    std::memcpy(capBuf.host, &caps[uint64_t(from) * W], uint64_t(rows) * W * 4);
    Encoder enc(gpu);
    draft.addContext(enc, capBuf, rows);
    enc.finish();
  };
  for (uint32_t p = 0; p < prompt; p += DraftModel::kMaxContextRows)
    addContext(p, std::min(DraftModel::kMaxContextRows, prompt - p));

  int bad = 0, checked = 0;
  double worstLogit = 0, worstEdge = 0;
  for (uint32_t a = prompt; a < prompt + uint32_t(count) && a + 1 < total; ++a) {
    const auto it = ref.find(a);
    if (it == ref.end() && !dump) {
      std::printf("anchor %u: not in the draft dump yet\n", a);
      break;
    }
    Encoder enc(gpu);
    draft.propose(enc, tokens[a]);
    const double seconds = enc.finish();
    const DraftModel::Lattice g = draft.lattice();
    if (dump) {
      std::fwrite(&a, 4, 1, dump);
      std::fwrite(g.ids, 4, P * C, dump);
      std::fwrite(g.logits, 4, P * C, dump);
      std::fwrite(g.edges, 4, P * C * C, dump);
    }
    if (it == ref.end()) {
      addContext(a, 1);
      continue;
    }
    const DraftModel::Lattice &c = it->second;
    int top1 = 0, overlap = 0;
    double logitDiff = 0, logitScale = 0, edgeDiff = 0, edgeScale = 0;
    for (uint32_t p = 0; p < P; ++p) {
      top1 += g.ids[p][0] == c.ids[p][0];
      std::map<uint32_t, uint32_t> where;
      for (uint32_t i = 0; i < C; ++i) where[c.ids[p][i]] = i;
      for (uint32_t i = 0; i < C; ++i) {
        logitScale = std::max(logitScale, double(std::fabs(c.logits[p][i])));
        const auto w = where.find(g.ids[p][i]);
        if (w == where.end()) continue;
        ++overlap;
        logitDiff = std::max(logitDiff, double(std::fabs(g.logits[p][i] - c.logits[p][w->second])));
      }
      // Edges by token pair: GPU (pred i, cand j) against the CPU's same tokens.
      for (uint32_t i = 0; i < (p ? C : 1u); ++i)
        for (uint32_t j = 0; j < C; ++j) {
          const auto wj = where.find(g.ids[p][j]);
          uint32_t ci = 0;
          if (p) {
            const uint32_t pred = g.ids[p - 1][i];
            const auto *row = c.ids[p - 1];
            const auto *hit = std::find(row, row + C, pred);
            if (hit == row + C) continue;
            ci = uint32_t(hit - row);
          }
          if (wj == where.end()) continue;
          const float ce = c.edges[p][ci][wj->second];
          edgeScale = std::max(edgeScale, double(std::fabs(ce)));
          edgeDiff = std::max(edgeDiff, double(std::fabs(g.edges[p][i][j] - ce)));
        }
    }
    const double lrel = logitDiff / std::max(logitScale, 1e-9), erel = edgeDiff / std::max(edgeScale, 1e-9);
    worstLogit = std::max(worstLogit, lrel);
    worstEdge = std::max(worstEdge, erel);
    const bool ok = top1 >= int(P) - 1 && overlap >= int(P * C) - 4 && lrel < 2e-3 && erel < 2e-3;
    bad += !ok;
    ++checked;
    std::printf("anchor %u: top-1 %d/%u, top-16 overlap %d/%u, logit diff %.2e of max, edge diff %.2e of max, "
                "%.2f ms GPU%s\n",
                a, top1, P, overlap, P * C, lrel, erel, seconds * 1e3, ok ? "" : "  MISMATCH");
    addContext(a, 1);
  }
  if (dump) std::fclose(dump);
  std::printf("%d of %d anchors match; worst logit diff %.2e, worst edge diff %.2e (of each lattice's max)\n",
              checked - bad, checked, worstLogit, worstEdge);
  return bad ? 1 : 0;
}
