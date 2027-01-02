#include "ref_commands.hpp"

#include "draft_ref.hpp"
#include "gguf.hpp"
#include "kernel_args.h"
#include "reference.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>
#include <vector>

namespace q4e {

namespace {

constexpr uint32_t kTargetMagicA = 0x44543451, kTargetMagicB = 0x45543451;
constexpr uint32_t kRoutesMagic = 0x52543451, kLatticeMagic = 0x4C443451;

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

int closeFile(FILE *f) { return f ? std::fclose(f) : 0; }
using FilePtr = std::unique_ptr<FILE, decltype(&closeFile)>;

FilePtr openFile(const char *path, const char *mode, const char *verb) {
  FilePtr f(std::fopen(path, mode), &closeFile);
  if (!f) throw std::runtime_error(std::string("cannot ") + verb + " " + path);
  return f;
}

struct TargetDump {
  uint32_t promptLen = 0;
  std::vector<uint32_t> tokens;
  std::vector<float> captures;
};

TargetDump readTargetDump(const char *path, bool withCaptures) {
  FilePtr in = openFile(path, "rb", "open");
  struct stat st {};
  if (::fstat(::fileno(in.get()), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 12)
    throw std::runtime_error("not a target dump");
  const uint64_t fileBytes = uint64_t(st.st_size);
  uint32_t header[3] = {};
  if (std::fread(header, 4, 3, in.get()) != 3 || (header[0] != kTargetMagicA && header[0] != kTargetMagicB) ||
      header[2] == 0 || header[1] > header[2]) {
    throw std::runtime_error("not a target dump");
  }
  const uint64_t tokBytes = uint64_t(header[2]) * 4ull;
  if (tokBytes > fileBytes - 12ull) throw std::runtime_error("short target dump");
  TargetDump out;
  out.promptLen = header[1];
  out.tokens.resize(header[2]);
  if (std::fread(out.tokens.data(), 4, header[2], in.get()) != header[2])
    throw std::runtime_error("short target dump");
  if (withCaptures) {
    const uint64_t capElems = uint64_t(header[2] - 1) * 5ull * 2048ull;
    uint64_t capBytes = 0;
    if (__builtin_mul_overflow(capElems, 4ull, &capBytes) || capBytes > fileBytes - 12ull - tokBytes)
      throw std::runtime_error("short target dump");
    out.captures.resize(capElems);
    if (std::fread(out.captures.data(), 4, out.captures.size(), in.get()) != out.captures.size())
      throw std::runtime_error("short target dump");
  }
  return out;
}

} // namespace

int refGreedy(const std::string &modelPath, const std::string &text, int count) {
  GgufModel model(modelPath);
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
    if (isStopToken(next)) break;
    logits = ref.step(next);
  }
  std::fprintf(stderr, "\ndecode: %.1f s for %d tokens\n", since(t1), count);
  return 0;
}

int refSpec(const std::string &modelPath, const std::string &draftPath, const std::string &text, int count) {
  GgufModel model(modelPath);
  Tokenizer tok(model);
  ref::Model target(model);
  Safetensors weights(draftPath);
  ref::Draft draft(weights, model);
  target.captureLayers = draft.captureLayers();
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
    return isStopToken(t);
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
      stop = emit(d);
      if (stop) break;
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
               cycles ? 1.0 + double(accepted) / cycles : 0.0, accepted, proposed);
  return 0;
}

int refTargetDump(const std::string &modelPath, const std::string &text, int count, const char *path) {
  if (count < 1) throw std::runtime_error("ref-target-dump: N must be at least 1");
  GgufModel model(modelPath);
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
    if (isStopToken(next)) break;
  }
  std::printf("\n");
  FilePtr f = openFile(path, "wb", "write");
  const uint32_t header[3] = {kTargetMagicB, promptLen, uint32_t(seq.size())};
  if (std::fwrite(header, 4, 3, f.get()) != 3 || std::fwrite(seq.data(), 4, seq.size(), f.get()) != seq.size() ||
      std::fwrite(caps.data(), 4, caps.size(), f.get()) != caps.size() ||
      std::fwrite(routes.data(), 1, routes.size(), f.get()) != routes.size() || std::fflush(f.get()) != 0)
    throw std::runtime_error(std::string("failed to write ") + path);
  std::fprintf(stderr, "%u prompt tokens, %zu generated\n", promptLen, seq.size() - promptLen);
  return 0;
}

int refTreeRoutes(const std::string &modelPath, const char *targetPath, const char *treesPath) {
  GgufModel model(modelPath);
  const TargetDump td = readTargetDump(targetPath, false);
  FilePtr rf = openFile(treesPath, "rb", "open");
  struct stat rst {};
  if (::fstat(::fileno(rf.get()), &rst) != 0 || !S_ISREG(rst.st_mode) || rst.st_size < 8)
    throw std::runtime_error("not a Q4TR file");
  const uint64_t rFileBytes = uint64_t(rst.st_size);
  uint64_t rPos = 8;
  uint32_t rh[2] = {};
  if (std::fread(rh, 4, 2, rf.get()) != 2 || rh[0] != kRoutesMagic) throw std::runtime_error("not a Q4TR file");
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
    uint32_t ch[3] = {};
    if (std::fread(ch, 4, 3, rf.get()) != 3) throw std::runtime_error("short Q4TR file");
    const uint32_t anchor = ch[0], accepted = ch[1], rows = ch[2];
    uint64_t entryBytes = 0;
    if (rows == 0 || rPos + 12ull > rFileBytes || __builtin_mul_overflow(uint64_t(rows), 8ull, &entryBytes) ||
        entryBytes > rFileBytes - rPos - 12ull)
      throw std::runtime_error("short Q4TR file");
    rPos += 12ull + entryBytes;
    std::vector<uint32_t> toks(rows);
    std::vector<int32_t> parents(rows);
    if (std::fread(toks.data(), 4, rows, rf.get()) != rows || std::fread(parents.data(), 4, rows, rf.get()) != rows)
      throw std::runtime_error("short Q4TR file");
    if (anchor > td.tokens.size())
      throw std::runtime_error("a tree of the Q4TR file is past the end of the target dump");
    while (stepped < anchor) base.step(td.tokens[stepped++]);
    std::vector<int> children(rows, 0);
    for (uint32_t r = 1; r < rows; ++r) {
      if (parents[r] < 0 || uint32_t(parents[r]) >= r)
        throw std::runtime_error("a row of the Q4TR file has no parent before it");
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
    tokenSum += double(accepted) + 1.0;
    std::printf("cycle %u: anchor %u, %u rows, %u accepted, %.1f experts a layer, %.0f MB of experts\n", c, anchor,
                rows, accepted, experts, bytes / 1e6);
    std::fflush(stdout);
  }
  std::printf("%u cycles: %.1f experts a layer, %.0f MB of experts a cycle, %.0f MB a token (%.2f tokens a cycle)\n",
              rh[1], rh[1] ? unionSum / rh[1] : 0.0, rh[1] ? bytesSum / rh[1] / 1e6 : 0.0,
              tokenSum > 0 ? bytesSum / tokenSum / 1e6 : 0.0, rh[1] ? tokenSum / rh[1] : 0.0);
  return 0;
}

int refDraftDump(const std::string &modelPath, const std::string &draftPath, const char *targetPath, const char *path) {
  const TargetDump td = readTargetDump(targetPath, true);
  const uint32_t promptLen = td.promptLen, total = uint32_t(td.tokens.size());
  GgufModel model(modelPath);
  Safetensors weights(draftPath);
  ref::Draft draft(weights, model);
  if (draft.captureLayers() != DraftConfig::kDefaultCaptureLayers)
    throw std::runtime_error("ref-draft-dump: target dumps record layers " +
                             formatCaptureLayers(DraftConfig::kDefaultCaptureLayers) + ", but this draft expects " +
                             formatCaptureLayers(draft.captureLayers()));
  draft.narrow = true;
  FilePtr f = openFile(path, "wb", "write");
  const auto flush = [&] { // after every anchor, so an interrupted dump can still be replayed
    if (std::fflush(f.get()) != 0 || std::ferror(f.get()))
      throw std::runtime_error(std::string("failed to write ") + path);
  };
  const uint32_t out[3] = {kLatticeMagic, promptLen, total};
  std::fwrite(out, 4, 3, f.get());
  flush();
  for (uint32_t a = 0; a + 1 < total; ++a) {
    if (a >= promptLen) {
      draft.propose(td.tokens[a]);
      uint32_t ids[7][16];
      float logits[7][16], edges[7][16][16] = {};
      for (uint32_t p = 0; p < 7; ++p)
        for (uint32_t c = 0; c < 16; ++c) {
          ids[p][c] = draft.top16[p][c];
          logits[p][c] = draft.top16Logits[p][c];
        }
      for (uint32_t p = 0; p < 7; ++p)
        for (uint32_t i = 0; i < (p ? 16u : 1u); ++i)
          for (uint32_t c = 0; c < 16; ++c)
            edges[p][i][c] = float(draft.edge(p, p ? ids[p - 1][i] : td.tokens[a], ids[p][c]));
      std::fwrite(&a, 4, 1, f.get());
      std::fwrite(ids, 4, 7 * 16, f.get());
      std::fwrite(logits, 4, 7 * 16, f.get());
      std::fwrite(edges, 4, 7 * 16 * 16, f.get());
      flush();
      std::fprintf(stderr, "anchor %u of %u\n", a, total - 2);
    }
    draft.addContext(a, &td.captures[uint64_t(a) * 5 * 2048]);
  }
  return 0;
}

int refDraftEval(const std::string &modelPath, const std::string &draftPath, const std::string &text, int count) {
  GgufModel model(modelPath);
  Tokenizer tok(model);
  ref::Model target(model);
  Safetensors weights(draftPath);
  ref::Draft draft(weights, model);
  target.captureLayers = draft.captureLayers();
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
  for (size_t a = 0; a < caps.size() && a + 8 <= seq.size(); ++a) {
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
    draft.addContext(uint32_t(a), caps[a].data());
  }
  std::printf("%d anchors; mean chain acceptance %.2f\n", evals, evals ? double(chainSum) / evals : 0.0);
  for (int p = 0; p < 7; ++p)
    std::printf("position %d: draft top-1 %d/%d, in top 16 %d/%d, selector with true predecessor %d/%d\n", p, hits[p],
                evals, inTop[p], evals, selHits[p], evals);
  return 0;
}

int replay(const char *targetPath, const char *latticePath, const TreePolicy &policy) {
  const TargetDump td = readTargetDump(targetPath, false);
  FilePtr lf = openFile(latticePath, "rb", "open");
  uint32_t lh[3] = {};
  if (std::fread(lh, 4, 3, lf.get()) != 3 || lh[0] != kLatticeMagic) throw std::runtime_error("not a lattice dump");
  std::map<uint32_t, Lattice> lattices;
  for (uint32_t a; std::fread(&a, 4, 1, lf.get()) == 1;) {
    Lattice &l = lattices[a];
    if (std::fread(l.ids, 4, 7 * 16, lf.get()) != 7 * 16 || std::fread(l.logits, 4, 7 * 16, lf.get()) != 7 * 16 ||
        std::fread(l.edges, 4, 7 * 16 * 16, lf.get()) != 7 * 16 * 16) {
      lattices.erase(a);
      break;
    }
  }
  uint32_t anchor = td.promptLen, cycles = 0, accepted = 0, drafted = 0, lookupCycles = 0, lookupAccepted = 0;
  LookupIndex lookup;
  LookupAcceptance lookupAcc;
  lookup.append(td.tokens.data(), std::min<size_t>(td.tokens.size(), size_t(anchor) + 1));
  while (anchor + 1 < td.tokens.size() && lattices.count(anchor)) {
    const Lattice &lat = lattices[anchor];
    const LookupMatch match = (policy.lookupRows > 0 && policy.rows > 0)
                                  ? lookup.proposals(std::min(policy.lookupRows, policy.rows))
                                  : LookupMatch{};
    const VerifyTree t = buildVerify(lat, td.tokens[anchor], match, lookupAcc, policy, maxVerifyDepth(anchor));
    uint32_t row = 0, n = 0;
    for (bool grew = true; grew && anchor + 1 + n < td.tokens.size();) {
      grew = false;
      for (uint32_t r = row + 1; r < t.tokens.size() && !grew; ++r)
        if (t.parents[r] == int32_t(row) && t.tokens[r] == td.tokens[anchor + 1 + n]) row = r, ++n, grew = true;
      lookupAccepted += grew && row < t.fromLookup.size() && t.fromLookup[row] != 0;
    }
    std::vector<uint32_t> truth(td.tokens.begin() + anchor + 1,
                                td.tokens.begin() + std::min<size_t>(td.tokens.size(), size_t(anchor) + 1 + n + 1));
    observeLookup(lat, t, match, truth, lookupAcc);
    lookup.append(truth);
    lookupCycles += t.lookupRows > 0;
    ++cycles, accepted += n, drafted += uint32_t(t.tokens.size()) - 1;
    anchor += n + 1;
  }
  if (anchor + 1 < td.tokens.size())
    std::fprintf(stderr, "replay: %s ends before anchor %u of %zu, so the averages leave out the rest\n", latticePath,
                 anchor, td.tokens.size() - 2);
  std::string name = policy.rows ? "tree of " + std::to_string(policy.rows) + " rows" : "chain of 7";
  if (policy.lookupRows) name += ", lookup up to " + std::to_string(policy.lookupRows);
  std::printf("%s: cycles %u  accepted/cycle %.2f  tokens/cycle %.2f  drafted/cycle %.1f  lookup rows in %u cycles, "
              "%u tokens accepted on them\n",
              name.c_str(), cycles, cycles ? double(accepted) / cycles : 0.0,
              cycles ? double(accepted + cycles) / cycles : 0.0, cycles ? double(drafted) / cycles : 0.0, lookupCycles,
              lookupAccepted);
  return 0;
}

} // namespace q4e
