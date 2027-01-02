// Checks what the GPU draft (src/draft.mm) proposes.
// draft_check GGUF METALLIB DRAFT
//   The head start: over random verify steps, proposeAhead has to follow the path the target takes and to give,
//   bit for bit, the lattice that accept and propose give without it. A reply that takes other rows must not go on.
//   Then a long prompt: read in chunks, or put back from a snapshot, it has to give the same lattice as 16 rows at a
//   time.
// draft_check GGUF METALLIB DRAFT --reference TEXT
//   The lattices after the target has read a text file, against the CPU reference (src/draft_ref.cpp) with the
//   same 4-bit weights.
// draft_check GGUF METALLIB DRAFT --dump TARGET_DUMP OUT
//   Writes the lattice at every generated anchor of a `gorilla-alloy ref-target-dump` file, for its `replay`.
#include "../src/draft.hpp"
#include "../src/draft_ref.hpp"
#include "../src/encoder.hpp"
#include "../src/kernel_args.h"
#include "../src/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q4e;

namespace {
constexpr uint32_t P = DraftModel::kProposals, C = DraftModel::kCandidates, W = DraftModel::kCaptureWidth;
constexpr uint32_t kRows = Engine::kMaxRows, kStops[] = {kStopTokenEndOfText, kStopTokenImEnd};
// Of a lattice's largest value: about twice what a correct build reaches on LICENSE.
constexpr double kReferenceLimit = 0.03;

void addContext(Gpu &gpu, DraftModel &draft, BufView captures, uint32_t rows, uint32_t following = 0) {
  Encoder enc(gpu);
  draft.addContext(enc, captures, rows, following);
  enc.finish();
}

void fillRandom(BufView captures, uint32_t rows, std::mt19937 &rng) {
  auto *values = reinterpret_cast<float *>(captures.host);
  for (uint32_t i = 0; i < rows * W; ++i) values[i] = float(int32_t(rng())) * 0x1p-31f;
}

// The GPU's copy of the target's token embedding.
BufView embeddingOf(Gpu &gpu, const GgufModel &model) {
  const Tensor &e = model.tensor("token_embd.weight");
  const BufView view = gpu.alloc(e.bytes, "embedding");
  std::memcpy(view.host, e.data, e.bytes);
  return view;
}

// A verify step at random: its tree, and the path that the target's next tokens take through it.
struct Step {
  std::vector<uint32_t> tokens{0}, path{0};
  std::vector<int32_t> parents{-1};
  uint32_t most; // rows to accept at most

  Step(std::mt19937 &rng, uint32_t *next) {
    const uint32_t rows = 1 + rng() % kRows;
    for (uint32_t r = 0; r < rows; ++r) next[r] = rng() % kStops[0];
    bool goesOn = true;
    for (uint32_t r = 1; r < rows; ++r) {
      const uint32_t tail = path.back();
      if (goesOn && rng() % 2) {
        if (rng() % 8 == 0) next[tail] = kStops[rng() % 2], goesOn = false; // a reply never takes a stop token's row
        parents.push_back(int32_t(tail));
        tokens.push_back(next[tail]);
        if (goesOn) path.push_back(r);
      } else {
        parents.push_back(int32_t(rng() % r));
        tokens.push_back(next[parents[r]] ^ 1u);
      }
    }
    most = 1 + rng() % rows;
    path.resize(std::min<size_t>(path.size(), most));
  }
};

// How many of 6 replies the draft judges wrongly: it has to stop those that took other rows than the GPU found, or
// another token after them, and no others.
uint32_t misjudged(DraftModel &draft, BufView argmax, BufView captures) {
  // The GPU takes rows 0 and 1. Token 5 follows every row, so each reply below differs in one thing only.
  const uint32_t tokens[] = {0, 5, 5}, end = 0;
  const int32_t parents[] = {-1, 0, 0};
  std::fill_n(reinterpret_cast<uint32_t *>(argmax.host), 3, 5u);
  const DraftModel::VerifyStep step{argmax, captures, tokens, parents, 3};
  const auto stops = [&](const std::vector<uint32_t> &path, uint32_t anchor) {
    draft.reset();
    draft.proposeAhead(step, 3);
    draft.accept(step, path);
    try {
      if (anchor == end)
        draft.finish();
      else
        draft.propose(anchor);
    } catch (const std::runtime_error &) {
      return true;
    }
    return false;
  };
  return stops({0, 1}, 5) + stops({0, 1}, end) + !stops({0}, 5) + !stops({0}, end) + !stops({0, 2}, 5) +
         !stops({0, 1}, 6);
}

// How many of 2 lattices after a long prompt are wrong: once read in two chunks, and once put back from a snapshot.
// The chunks are longer together than the draft's window of 2,048 positions, so the first one's start is skipped.
uint32_t longPrompt(Gpu &gpu, DraftModel &chunked, DraftModel &plain, std::mt19937 &rng) {
  constexpr uint32_t rows = 1100, anchor = 5;
  const BufView captures = gpu.alloc(uint64_t(rows) * W * 4, "chunk");
  chunked.reset();
  plain.reset();
  for (const uint32_t following : {rows, 0u}) {
    fillRandom(captures, rows, rng);
    addContext(gpu, chunked, captures, rows, following);
    for (uint32_t r = 0; r < rows; r += kRows)
      addContext(gpu, plain, at(captures, uint64_t(r) * W), std::min(kRows, rows - r));
  }
  const DraftModel::Lattice expected = plain.propose(anchor);
  const auto differs = [&] {
    const DraftModel::Lattice got = chunked.propose(anchor);
    return std::memcmp(&got, &expected, sizeof got) != 0;
  };
  DraftModel::Snapshot snapshot;
  chunked.saveSnapshot(snapshot);
  const uint32_t read = differs();
  addContext(gpu, chunked, captures, rows); // writes over about half of the window
  chunked.restoreSnapshot(snapshot);
  return read + differs();
}

int headStart(Gpu &gpu, const GgufModel &model, const Safetensors &weights) {
  const BufView embedding = embeddingOf(gpu, model);
  DraftModel plain(gpu, weights, model, embedding), ahead(gpu, weights, model, embedding);
  const BufView captures = gpu.alloc(uint64_t(kRows) * W * 4, "captures"), argmax = gpu.alloc(kRows * 4, "argmax"),
                copied = gpu.alloc(uint64_t(kRows) * W * 4, "copied");
  auto *next = reinterpret_cast<uint32_t *>(argmax.host);
  std::mt19937 rng(1);
  const auto fill = [&] { fillRandom(captures, kRows, rng); };

  fill();
  const uint32_t wrong = misjudged(ahead, argmax, captures);
  std::printf("mismatch: %u of 6 replies stopped or kept wrongly\n", wrong);

  uint32_t steps = 0, differ = 0;
  for (const uint32_t context : {16u, 240u, 500u, 2032u}) { // 240 crosses 256; 500 covers mid-context; 2032 wraps 2,048
    plain.reset();
    ahead.reset();
    while (plain.contextLength() < context) {
      fill();
      addContext(gpu, plain, captures, kRows);
      addContext(gpu, ahead, captures, kRows);
    }
    for (uint32_t i = 0; i < 40; ++i, ++steps) {
      const Step step(rng, next);
      fill();
      const DraftModel::VerifyStep verify{argmax, captures, step.tokens.data(), step.parents.data(),
                                          uint32_t(step.tokens.size())};
      ahead.proposeAhead(verify, step.most);
      ahead.accept(verify, step.path);
      const uint32_t rows = uint32_t(step.path.size());
      if (i % 2) {
        plain.accept(verify, step.path);
      } else { // copied here, since a kernel that gathers the wrong rows would do so in both routes
        for (uint32_t r = 0; r < rows; ++r)
          std::memcpy(copied.host + uint64_t(r) * W * 4, captures.host + uint64_t(step.path[r]) * W * 4, W * 4);
        addContext(gpu, plain, copied, rows);
      }
      const uint32_t anchor = next[step.path.back()];
      const DraftModel::Lattice a = ahead.propose(anchor), b = plain.propose(anchor);
      differ += std::memcmp(&a, &b, sizeof a) != 0;
    }
  }
  std::printf("head start: %u of %u lattices differ from those without it\n", differ, steps);

  const uint32_t prompts = longPrompt(gpu, ahead, plain, rng);
  std::printf("long prompt: %u of 2 lattices differ from the one after its rows 16 at a time\n", prompts);
  return differ || wrong || prompts ? 1 : 0;
}

double gap(double a, double b) {
  const double d = std::fabs(a - b);
  return std::isnan(d) ? INFINITY : d;
}

int againstReference(const char *gguf, const char *metallib, const Safetensors &weights, const char *textPath) {
  Engine engine(gguf, metallib);
  DraftModel draft(engine.gpu(), weights, engine.model(), engine.embedding);
  engine.setCaptureLayers(draft.captureLayers());
  ref::Draft reference(weights, engine.model());
  reference.narrow = reference.fourBit = true;
  std::ifstream in(textPath, std::ios::binary);
  if (!in) throw std::runtime_error(std::string("cannot read ") + textPath);
  const std::vector<uint32_t> tokens =
      chatTokens(Tokenizer(engine.model()), {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()});

  // A block that the window's end cuts through starts at 2,044, and from 2,060 on the ring has been written over.
  double worst = 0;
  uint32_t anchors = 0;
  engine.reset();
  for (const uint32_t position : {20u, 45u, 400u, 2044u, 2060u, 2100u}) {
    if (position >= tokens.size()) throw std::runtime_error("the text is too short");
    while (draft.contextLength() < position) {
      const uint32_t at = draft.contextLength(), rows = std::min(kRows, position - at);
      engine.forward(&tokens[at], rows);
      engine.accept(rows);
      reference.addContext(at, reinterpret_cast<const float *>(engine.s.captures.host), rows);
      addContext(engine.gpu(), draft, engine.s.captures, rows);
    }
    const uint32_t anchor = tokens[position];
    const DraftModel::Lattice lattice = draft.propose(anchor);
    reference.propose(anchor);
    double logitGap = 0, logitTop = 0, edgeGap = 0, edgeTop = 0;
    for (uint32_t p = 0; p < P; ++p)
      for (uint32_t c = 0; c < C; ++c) {
        // The token's own logit, and that of the token the reference ranks here: no better one may be missing.
        const uint32_t token = lattice.ids[p][c];
        const double logit = lattice.logits[p][c], ranked = reference.top16Logits[p][c];
        logitTop = std::max(logitTop, std::fabs(ranked));
        logitGap = std::max({logitGap, gap(logit, reference.logit(p, token)), gap(logit, ranked)});
        for (uint32_t i = 0; i < (p ? C : 1u); ++i) {
          const double edge = reference.edge(p, p ? lattice.ids[p - 1][i] : anchor, token);
          edgeTop = std::max(edgeTop, std::fabs(edge));
          edgeGap = std::max(edgeGap, gap(lattice.edges[p][i][c], edge));
        }
      }
    logitGap /= logitTop, edgeGap /= edgeTop;
    std::printf("position %4u: logits off by up to %.2f%% of the largest, edges by %.2f%%\n", position, logitGap * 100,
                edgeGap * 100);
    worst = std::max({worst, logitGap, edgeGap});
    ++anchors;
  }
  const bool ok = worst <= kReferenceLimit;
  std::printf("%u lattices against the CPU reference: worst %.2f%% (limit %.0f%%)  %s\n", anchors, worst * 100,
              kReferenceLimit * 100, ok ? "ok" : "FAILED");
  return ok ? 0 : 1;
}

// Q4DL: prompt length, token count, then per anchor a: a and its lattice, as `gorilla-alloy ref-draft-dump` does.
int dump(Gpu &gpu, const GgufModel &model, const Safetensors &weights, const char *targetPath, const char *outPath) {
  std::ifstream in(targetPath, std::ios::binary);
  uint32_t header[3] = {};
  in.read(reinterpret_cast<char *>(header), sizeof header);
  if (header[0] != 0x44543451 && header[0] != 0x45543451) throw std::runtime_error("not a target dump");
  const uint32_t prompt = header[1], total = header[2];
  std::vector<uint32_t> tokens(total);
  in.read(reinterpret_cast<char *>(tokens.data()), std::streamsize(total) * 4);

  DraftModel draft(gpu, weights, model, embeddingOf(gpu, model));
  if (draft.captureLayers() != DraftConfig::kDefaultCaptureLayers)
    throw std::runtime_error("target dumps record layers " + formatCaptureLayers(DraftConfig::kDefaultCaptureLayers) +
                             ", but this draft expects " + formatCaptureLayers(draft.captureLayers()));
  const BufView captures = gpu.alloc(W * 4, "captures");
  std::ofstream out(outPath, std::ios::binary);
  header[0] = 0x4C443451;
  out.write(reinterpret_cast<const char *>(header), sizeof header);
  for (uint32_t a = 0; a + 1 < total; ++a) {
    if (a >= prompt) {
      const DraftModel::Lattice lattice = draft.propose(tokens[a]);
      out.write(reinterpret_cast<const char *>(&a), sizeof a);
      out.write(reinterpret_cast<const char *>(&lattice), sizeof lattice);
    }
    in.read(reinterpret_cast<char *>(captures.host), W * 4);
    addContext(gpu, draft, captures, 1);
  }
  if (!in || !out.flush()) throw std::runtime_error("a short target dump, or no room for the lattices");
  return 0;
}
} // namespace

int main(int argc, char **argv) {
  const std::string mode = argc > 4 ? argv[4] : "";
  const bool toReference = argc == 6 && mode == "--reference", toDump = argc == 7 && mode == "--dump";
  if (argc != 4 && !toReference && !toDump) {
    std::fprintf(stderr, "usage: draft_check GGUF METALLIB DRAFT [--reference TEXT | --dump TARGET_DUMP OUT]\n");
    return 2;
  }
  try {
    const Safetensors weights(argv[3]);
    if (toReference) return againstReference(argv[1], argv[2], weights, argv[5]);
    const GgufModel model(argv[1]);
    Gpu gpu(argv[2]);
    if (toDump) return dump(gpu, model, weights, argv[5], argv[6]);
    return headStart(gpu, model, weights);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "draft_check: %s\n", e.what());
    return 1;
  }
}
