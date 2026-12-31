#include "verify_tree.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace q4e {

namespace {

constexpr uint32_t P = Lattice::kProposals, C = Lattice::kCandidates;

// Position p's candidate scores after the candidate `pred` of position p - 1
// (position 0's predecessor 0 is the anchor), and their softmax.
void probabilities(const Lattice &l, uint32_t p, uint32_t pred, double *scores, double *q) {
  double top = -INFINITY;
  for (uint32_t c = 0; c < C; ++c) top = std::max(top, scores[c] = double(l.logits[p][c]) + l.edges[p][pred][c]);
  double mass = 0;
  for (uint32_t c = 0; c < C; ++c) mass += q[c] = std::exp(scores[c] - top);
  for (uint32_t c = 0; c < C; ++c) q[c] /= mass;
}

LookupAgreement tokenAgreement(uint32_t token, uint32_t depth, const Lattice &l) {
  if (depth >= P) return LookupAgreement::Unknown;
  if (l.ids[depth][0] == token) return LookupAgreement::Top;
  for (uint32_t c = 1; c < C; ++c)
    if (l.ids[depth][c] == token) return LookupAgreement::Candidate;
  return LookupAgreement::Absent;
}

} // namespace

VerifyTree buildVerify(const Lattice &l, uint32_t anchor, const LookupMatch &match,
                       const LookupAcceptance &acceptance, const TreePolicy &policy, uint32_t deepest, bool sampled) {
  VerifyTree t{{anchor}, {-1}, {0}, {1.0}, 0};
  const uint32_t draftDepth = std::min(P, deepest);
  double scores[C], q[C];
  if (policy.rows == 0) {
    uint32_t pred = 0;
    for (uint32_t p = 0; p < draftDepth; ++p) {
      probabilities(l, p, pred, scores, q);
      uint32_t best = 0;
      for (uint32_t c = 1; c < C; ++c)
        if (scores[c] > scores[best]) best = c;
      t.tokens.push_back(l.ids[p][best]);
      t.parents.push_back(int32_t(p));
      t.fromLookup.push_back(0);
      pred = best;
    }
    return t;
  }
  if (policy.rows >= kMaxVerifyRows) throw std::runtime_error("a verify tree takes at most 15 draft rows");

  const uint32_t chainLen =
      (policy.lookupRows > 0 && match.length >= kLookupShortest)
          ? uint32_t(std::min<size_t>({match.tokens.size(), policy.lookupRows, policy.rows, deepest}))
          : 0u;
  double chainRates[kMaxVerifyRows] = {};
  for (uint32_t d = 0; d < chainLen; ++d) {
    const LookupAgreement ag = tokenAgreement(match.tokens[d], d, l);
    double r = double(acceptance.rate(match.length, d, ag));
    // When a lookup token is not even in the draft's top-16 candidates, discount
    // it so an edit boundary does not evict a confident draft continuation.
    if (ag == LookupAgreement::Absent) r *= 0.35;
    chainRates[d] = r;
  }

  struct Row {
    uint32_t depth, candIndex;
    double estimate;
    bool onChain;
    bool draftExpanded;
  };
  struct Entry {
    double estimate;
    uint32_t parent, depth, candIndex, token;
    bool fromChain;
  };

  std::vector<Row> rows{{0, 0, 1.0, chainLen > 0, true}};
  std::vector<Entry> entries;

  const auto chance = [&](double x, uint32_t p) {
    x = std::clamp(x, 1e-6, 1 - 1e-6);
    return 1.0 / (1.0 + std::exp(-(policy.slope * std::log(x / (1.0 - x)) + policy.intercepts[p])));
  };

  const auto expandDraft = [&](uint32_t row, uint32_t predCand, double rowEstimate) {
    const Row &r = rows[row];
    if (r.depth >= draftDepth) return;
    probabilities(l, r.depth, r.depth ? predCand : 0, scores, q);
    uint32_t order[C];
    std::iota(order, order + C, 0u);
    std::stable_sort(order, order + C, [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
    double left = 1.0, previous = 1.0;
    for (uint32_t k = 0; k < std::min(policy.children, C); ++k) {
      const uint32_t c = order[k];
      const uint32_t tok = l.ids[r.depth][c];
      const double own = std::min({chance(q[c], r.depth), left, previous});
      left -= own;
      previous = own;
      entries.push_back({rowEstimate * own, row, r.depth, c, tok, false});
    }
  };

  expandDraft(0, 0, 1.0);
  if (chainLen > 0) entries.push_back({chainRates[0], 0, 0, 0, match.tokens[0], true});

  while (rows.size() < policy.rows + 1 && !entries.empty()) {
    auto best = entries.begin();
    for (auto it = entries.begin(); it != entries.end(); ++it)
      if (it->estimate > best->estimate) best = it;
    const Entry e = *best;
    if (e.estimate < policy.leastEstimate) break;
    entries.erase(best);

    // Deduplicate: a lookup token and a draft candidate can propose the same (parent, token).
    uint32_t existing = 0;
    for (uint32_t r = e.parent + 1; r < rows.size(); ++r)
      if (t.parents[r] == int32_t(e.parent) && t.tokens[r] == e.token) {
        existing = r;
        break;
      }

    if (existing != 0) {
      if (e.fromChain) {
        if (e.depth + 1 < chainLen)
          entries.push_back({e.estimate * chainRates[e.depth + 1], existing, e.depth + 1, 0, match.tokens[e.depth + 1], true});
      } else if (!rows[existing].draftExpanded) {
        rows[existing].candIndex = e.candIndex;
        rows[existing].draftExpanded = true;
        expandDraft(existing, e.candIndex, e.estimate);
      }
      continue;
    }

    const uint32_t newRow = uint32_t(rows.size());
    const bool onChain = rows[e.parent].onChain && e.depth < chainLen && e.token == match.tokens[e.depth];
    rows.push_back({e.depth + 1, e.candIndex, e.estimate, onChain, !e.fromChain});
    t.tokens.push_back(e.token);
    t.parents.push_back(int32_t(e.parent));
    t.fromLookup.push_back(e.fromChain ? 1 : 0);
    t.estimates.push_back(e.estimate);

    if (e.fromChain) {
      if (e.depth + 1 < chainLen)
        entries.push_back({e.estimate * chainRates[e.depth + 1], newRow, e.depth + 1, 0, match.tokens[e.depth + 1], true});
    } else {
      expandDraft(newRow, e.candIndex, e.estimate);
    }
  }

  constexpr size_t kNarrowRows = 8;
  double wideGain = 0;
  for (size_t r = kNarrowRows; r < t.tokens.size(); ++r) wideGain += t.estimates[r] - policy.leastEstimate;
  if (sampled && t.tokens.size() > kNarrowRows && wideGain < policy.leastWideGain) {
    t.tokens.resize(kNarrowRows);
    t.parents.resize(kNarrowRows);
    t.fromLookup.resize(kNarrowRows);
    t.estimates.resize(kNarrowRows);
  }
  t.lookupRows = uint32_t(std::count(t.fromLookup.begin(), t.fromLookup.end(), 1));
  return t;
}

void observeLookup(const Lattice &lattice, const VerifyTree &tree, const LookupMatch &match,
                   const std::vector<uint32_t> &acceptedTokens, LookupAcceptance &acceptance) {
  if (match.length < kLookupShortest || match.tokens.empty()) return;
  std::vector<LookupAgreement> verified;
  uint32_t accepted = 0;
  uint32_t row = 0;
  for (uint32_t d = 0; d < match.tokens.size() && d < acceptedTokens.size(); ++d) {
    uint32_t child = 0;
    for (uint32_t r = row + 1; r < tree.tokens.size(); ++r)
      if (tree.parents[r] == int32_t(row) && tree.tokens[r] == match.tokens[d]) {
        child = r;
        break;
      }
    if (child == 0) break;
    verified.push_back(tokenAgreement(match.tokens[d], d, lattice));
    if (acceptedTokens[d] != match.tokens[d]) break;
    ++accepted;
    row = child;
  }
  if (!verified.empty()) acceptance.observe(match.length, verified, accepted);
}

} // namespace q4e
