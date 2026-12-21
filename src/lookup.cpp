// Prompt-lookup suffix index and Bayesian acceptance model.
// LookupAcceptance::kPrior is adapted from splash
// (https://github.com/incoai/splash, Apache-2.0, runtime/model/LookupProposals.{hpp,cpp}).
#include "lookup.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace q4e {

namespace {
constexpr size_t kInitTableSlots = 256;

inline uint64_t mix64(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
} // namespace

LookupIndex::LookupIndex() : nodes_(1), table_(kInitTableSlots) {}

void LookupIndex::reset() {
  tokens_.clear();
  nodes_.assign(1, Node{});
  table_.assign(kInitTableSlots, Edge{});
  occupied_ = 0;
  match_ = {};
}

size_t LookupIndex::findSlot(uint32_t parent, uint32_t pos) const {
  const uint32_t depth = nodes_[parent].depth;
  const uint32_t tok0 = tokens_[pos - depth];
  uint64_t key = (uint64_t(parent) << 32) | tok0;
  if (parent == 0) {
    key ^= uint64_t(tokens_[pos - 1]) * 0xbf58476d1ce4e5b9ULL;
    key ^= uint64_t(tokens_[pos - 2]) * 0x94d049bb133111ebULL;
  }
  const size_t mask = table_.size() - 1;
  for (size_t slot = size_t(mix64(key)) & mask;; slot = (slot + 1) & mask) {
    const Edge e = table_[slot];
    if (e.child == 0) return slot;
    if (e.parent != parent) continue;
    const uint32_t prev = latestEnd(e.child);
    if (tokens_[prev - depth] == tok0 &&
        (parent != 0 || (tokens_[prev - 1] == tokens_[pos - 1] && tokens_[prev - 2] == tokens_[pos - 2])))
      return slot;
  }
}

void LookupIndex::growTable() {
  std::vector<Edge> old(table_.size() * 2);
  table_.swap(old);
  for (const Edge &e : old)
    if (e.child != 0) table_[findSlot(e.parent, latestEnd(e.child))] = e;
}

void LookupIndex::insertPos(uint32_t pos) {
  if ((occupied_ + 1) * 4 > table_.size() * 3) growTable();
  match_ = {};
  uint32_t parent = 0;
  for (;;) {
    Node &node = nodes_[parent];
    const uint32_t tok = tokens_[pos - node.depth];
    uint32_t *link = nullptr;
    if (parent != 0 && node.first.token == tok)
      link = &node.first.child;
    else if (parent != 0 && node.second.token == tok)
      link = &node.second.child;
    else {
      Edge &edge = table_[findSlot(parent, pos)];
      if (edge.child == 0) {
        edge = {parent, kLeafBit | pos};
        ++occupied_;
        return;
      }
      link = &edge.child;
    }
    const uint32_t child = *link;
    const uint32_t old = latestEnd(child);
    const uint32_t targetDepth = (child & kLeafBit) ? std::min(kLookupLongest, old + 1) : nodes_[child].depth;
    uint32_t common = parent != 0 ? node.depth + 1 : kLookupShortest;
    while (common < targetDepth && tokens_[pos - common] == tokens_[old - common]) ++common;
    match_ = {common, old};
    if ((child & kLeafBit) && common == targetDepth) {
      *link = kLeafBit | pos;
      return;
    }
    if (common < targetDepth) {
      const uint32_t splitId = uint32_t(nodes_.size());
      *link = splitId;
      Node split;
      split.depth = common;
      split.end = pos;
      split.first = {tokens_[old - common], child};
      split.second = {tokens_[pos - common], kLeafBit | pos};
      nodes_.push_back(split);
      return;
    }
    nodes_[child].end = pos;
    parent = child;
  }
}

void LookupIndex::append(const uint32_t *tokens, size_t count) {
  if (count == 0) return;
  if (count > size_t(kLeafBit) - tokens_.size()) throw std::length_error("LookupIndex overflow");
  const uint32_t start = uint32_t(tokens_.size());
  tokens_.insert(tokens_.end(), tokens, tokens + count);
  for (uint32_t pos = std::max(start, kLookupShortest - 1); pos < uint32_t(tokens_.size()); ++pos) insertPos(pos);
}

LookupMatch LookupIndex::proposals(uint32_t depth) const {
  LookupMatch out;
  if (match_.length == 0) return out;
  out.length = match_.length;
  const size_t begin = size_t(match_.end) + 1;
  const size_t end = std::min(tokens_.size(), begin + size_t(depth));
  out.tokens.assign(tokens_.begin() + begin, tokens_.begin() + end);
  return out;
}

const LookupAcceptance::PriorTable LookupAcceptance::kPrior{{
    {{{0.966f, 0.214f, 0.125f, 0.648f},
      {0.973f, 0.307f, 0.232f, 0.709f},
      {0.980f, 0.516f, 0.559f, 0.787f},
      {0.979f, 0.652f, 0.732f, 0.830f},
      {0.973f, 0.569f, 0.551f, 0.856f},
      {0.979f, 0.634f, 0.617f, 0.911f}}},
    {{{0.975f, 0.249f, 0.153f, 0.749f},
      {0.980f, 0.349f, 0.276f, 0.798f},
      {0.985f, 0.564f, 0.614f, 0.857f},
      {0.984f, 0.694f, 0.775f, 0.888f},
      {0.980f, 0.616f, 0.607f, 0.906f},
      {0.984f, 0.678f, 0.670f, 0.943f}}},
    {{{0.981f, 0.307f, 0.163f, 0.812f},
      {0.985f, 0.419f, 0.292f, 0.851f},
      {0.989f, 0.634f, 0.633f, 0.897f},
      {0.988f, 0.753f, 0.789f, 0.920f},
      {0.985f, 0.682f, 0.626f, 0.933f},
      {0.989f, 0.738f, 0.688f, 0.960f}}},
    {{{0.987f, 0.327f, 0.220f, 0.867f},
      {0.990f, 0.441f, 0.374f, 0.896f},
      {0.992f, 0.655f, 0.714f, 0.929f},
      {0.992f, 0.770f, 0.844f, 0.946f},
      {0.990f, 0.702f, 0.708f, 0.955f},
      {0.992f, 0.756f, 0.761f, 0.973f}}},
    {{{0.995f, 0.648f, 0.439f, 0.935f},
      {0.996f, 0.750f, 0.624f, 0.950f},
      {0.997f, 0.878f, 0.874f, 0.967f},
      {0.997f, 0.927f, 0.937f, 0.975f},
      {0.996f, 0.899f, 0.871f, 0.979f},
      {0.997f, 0.921f, 0.898f, 0.988f}}},
    {{{0.999f, 0.955f, 0.859f, 0.993f},
      {1.000f, 0.972f, 0.928f, 0.995f},
      {1.000f, 0.988f, 0.982f, 0.997f},
      {1.000f, 0.993f, 0.992f, 0.997f},
      {1.000f, 0.990f, 0.981f, 0.998f},
      {1.000f, 0.993f, 0.986f, 0.999f}}},
}};

uint32_t LookupAcceptance::lengthBucket(uint32_t length) {
  if (length < kLookupShortest) return 0;
  return std::min(uint32_t(std::bit_width(length)) - 2u, kLengthBuckets - 1u);
}

uint32_t LookupAcceptance::depthBucket(uint32_t depth) {
  return std::min(uint32_t(std::bit_width(depth)), kDepthBuckets - 1u);
}

float LookupAcceptance::rate(uint32_t matchLength, uint32_t depth, LookupAgreement agreement) const {
  const uint32_t lb = lengthBucket(matchLength), db = depthBucket(depth), ag = uint32_t(agreement);
  const Count &c = counts_[lb][db][ag];
  return float((c.accepted + kPriorWeight * double(kPrior[lb][db][ag])) / (c.labels + kPriorWeight));
}

void LookupAcceptance::observe(uint32_t matchLength, const std::vector<LookupAgreement> &verified, uint32_t accepted) {
  if (matchLength < kLookupShortest || verified.empty()) return;
  const uint32_t lb = lengthBucket(matchLength);
  const size_t labels = std::min<size_t>(size_t(accepted) + 1, verified.size());
  const double decay = std::exp2(-double(labels) / kHalfLife);
  for (auto &depths : counts_)
    for (auto &agreements : depths)
      for (Count &c : agreements) {
        c.accepted *= decay;
        c.labels *= decay;
      }
  for (uint32_t d = 0; d < labels; ++d) {
    auto &cells = counts_[lb][depthBucket(d)];
    const double y = d < accepted ? 1.0 : 0.0;
    const auto update = [&](LookupAgreement ag) {
      Count &c = cells[uint32_t(ag)];
      c.accepted += y;
      c.labels += 1.0;
    };
    update(verified[d]);
    if (verified[d] != LookupAgreement::Unknown) update(LookupAgreement::Unknown);
  }
}

void LookupAcceptance::reset() { counts_ = {}; }

LookupMatch lookupChain(const std::vector<uint32_t> &h, uint32_t depth) {
  LookupMatch best;
  const size_t end = h.size();
  if (end <= kLookupShortest) return best;
  size_t at = 0;
  for (size_t i = end - 1; i-- > kLookupShortest - 1;) {
    const size_t cap = std::min<size_t>(kLookupLongest, i + 1);
    uint32_t n = 0;
    while (n < cap && h[i - n] == h[end - 1 - n]) ++n;
    if (n >= kLookupShortest && n > best.length) best.length = n, at = i;
  }
  if (best.length) best.tokens.assign(h.begin() + at + 1, h.begin() + std::min<size_t>(end, at + 1 + depth));
  return best;
}

} // namespace q4e
