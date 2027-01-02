// The verify-tree planner on random lattices and lookup matches: what every tree must hold, and which rows win.
#include "../src/verify_tree.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <stdexcept>
#include <utility>

using namespace q4e;

static int gFails = 0;
static void check(bool ok, const char *what) {
  if (ok) return;
  std::fprintf(stderr, "FAIL: %s\n", what);
  ++gFails;
}

static Lattice randomLattice(std::mt19937 &rng, float spread) {
  std::normal_distribution<float> value(0.f, spread);
  Lattice l;
  for (uint32_t p = 0; p < Lattice::kProposals; ++p)
    for (uint32_t c = 0; c < Lattice::kCandidates; ++c) {
      l.ids[p][c] = 100 * (p + 1) + c;
      l.logits[p][c] = value(rng);
      for (uint32_t from = 0; from < Lattice::kCandidates; ++from) l.edges[p][from][c] = value(rng);
    }
  return l;
}

static void checkShape(const VerifyTree &t, uint32_t anchor, uint32_t rows) {
  const size_t n = t.tokens.size();
  check(n >= 1 && n <= rows + 1 && t.parents.size() == n && t.fromLookup.size() == n && t.estimates.size() == n,
        "one entry per row, within the budget");
  check(t.tokens[0] == anchor && t.parents[0] == -1, "row 0 is the anchor");
  std::set<std::pair<int32_t, uint32_t>> seen;
  for (size_t r = 1; r < n; ++r) {
    check(t.parents[r] >= 0 && size_t(t.parents[r]) < r, "a parent comes before its row");
    check(t.estimates[r] <= t.estimates[t.parents[r]], "a row is no likelier than its parent");
    check(t.estimates[r] <= t.estimates[r - 1], "rows come best first");
    check(seen.insert({t.parents[r], t.tokens[r]}).second, "no token twice under one parent");
  }
  check(t.lookupRows == uint32_t(std::count(t.fromLookup.begin(), t.fromLookup.end(), 1)), "lookupRows counts them");
}

int main() {
  std::mt19937 rng(7);
  const LookupAcceptance acceptance;
  LookupMatch match{64, {}};
  for (uint32_t d = 0; d < kMaxVerifyRows - 1; ++d) match.tokens.push_back(9000 + d);

  for (int i = 0; i < 500; ++i) {
    const Lattice l = randomLattice(rng, float(i % 10));
    TreePolicy policy;
    policy.rows = 1 + i % (kMaxVerifyRows - 1);
    LookupMatch found = i % 3 ? match : LookupMatch{};
    // Half of the matches propose tokens that the draft proposes too.
    if (i % 3 == 1)
      for (uint32_t p = 0; p < Lattice::kProposals; ++p) found.tokens[p] = l.ids[p][rng() % 4];
    checkShape(buildVerify(l, 5, found, acceptance, policy), 5, policy.rows);
    // With a depth limit, the same tree without the rows below it, or with others in their place.
    policy.rows = i % 5 ? policy.rows : 0;
    for (uint32_t deepest = 0; deepest < 9; ++deepest) {
      const VerifyTree t = buildVerify(l, 5, found, acceptance, policy, deepest);
      checkShape(t, 5, policy.rows ? policy.rows : Lattice::kProposals);
      std::vector<uint32_t> depth(t.tokens.size());
      for (size_t r = 1; r < depth.size(); ++r) depth[r] = depth[t.parents[r]] + 1;
      check(*std::max_element(depth.begin(), depth.end()) <= deepest, "no row is below the depth limit");
      check(deepest == 0 || depth.size() > 1, "a limit above 0 leaves rows");
    }
  }

  // A draft that is certain gives one chain of its best tokens, whether or not the policy builds a tree.
  Lattice sure = randomLattice(rng, 0.f);
  for (auto &logits : sure.logits) logits[3] = 50.f;
  for (const uint32_t rows : {0u, 7u}) {
    TreePolicy policy;
    policy.rows = rows;
    const VerifyTree t = buildVerify(sure, 5, {}, acceptance, policy);
    checkShape(t, 5, rows ? rows : Lattice::kProposals);
    check(t.tokens.size() == 8, "a chain of every proposal");
    for (uint32_t p = 0; p < Lattice::kProposals && p + 1 < t.tokens.size(); ++p)
      check(t.tokens[p + 1] == sure.ids[p][3] && t.parents[p + 1] == int32_t(p), "the best token at each position");
  }

  // A long match that the draft agrees with goes on past the draft's last proposal.
  LookupMatch agreed = match;
  for (uint32_t p = 0; p < Lattice::kProposals; ++p) agreed.tokens[p] = sure.ids[p][3];
  TreePolicy wide;
  wide.rows = kMaxVerifyRows - 1;
  const VerifyTree both = buildVerify(sure, 5, agreed, acceptance, wide);
  for (uint32_t d = Lattice::kProposals; d < Lattice::kProposals + 3; ++d)
    check(std::find(both.tokens.begin(), both.tokens.end(), 9000u + d) != both.tokens.end(),
          "the lookup chain reaches past the draft");

  // A tree with a threshold is the start of the same tree without it: the rows that reach the threshold.
  uint32_t stayed = 0, went = 0, narrow = 0;
  for (int i = 0; i < 200; ++i) {
    const Lattice l = randomLattice(rng, 1.f + float(i % 4));
    TreePolicy every, some;
    every.rows = some.rows = kMaxVerifyRows - 1;
    every.leastEstimate = 0;
    some.leastEstimate = 0.05 * (i % 8);
    const VerifyTree all = buildVerify(l, 5, match, acceptance, every),
                     cut = buildVerify(l, 5, match, acceptance, some);
    const size_t keep = std::count_if(all.estimates.begin(), all.estimates.end(),
                                      [&](double estimate) { return estimate >= some.leastEstimate; });
    check(all.tokens.size() == kMaxVerifyRows, "a tree without a threshold uses every row");
    check(cut.tokens.size() == keep && std::equal(cut.tokens.begin(), cut.tokens.end(), all.tokens.begin()) &&
              std::equal(cut.parents.begin(), cut.parents.end(), all.parents.begin()),
          "a threshold drops the rows below it and no others");
    checkShape(cut, 5, some.rows);

    // In a sampled reply, the rows past the eighth stay together or go together, by what they gain in all.
    some.leastWideGain = 0.1 * (i % 5);
    double gain = 0;
    for (size_t r = 8; r < cut.estimates.size(); ++r) gain += cut.estimates[r] - some.leastEstimate;
    const size_t full = cut.tokens.size(), want = full > 8 && gain < some.leastWideGain ? 8 : full;
    const VerifyTree chosen = buildVerify(l, 5, match, acceptance, some, kMaxVerifyRows - 1, true);
    check(chosen.tokens.size() == want &&
              std::equal(chosen.tokens.begin(), chosen.tokens.end(), cut.tokens.begin()),
          "a wide tree gains enough, and a narrow one is its first eight rows");
    checkShape(chosen, 5, some.rows);
    ++(full <= 8 ? narrow : want == 8 ? went : stayed);
  }
  check(stayed && went && narrow, "the trees above include wide, shortened and narrow ones");

  wide.rows = kMaxVerifyRows;
  bool refused = false;
  try {
    buildVerify(sure, 5, {}, acceptance, wide);
  } catch (const std::runtime_error &) {
    refused = true;
  }
  check(refused, "a tree larger than a step is refused");

  // maxVerifyDepth prevents straddling kVerifyQsaThreshold = 2051.
  check(maxVerifyDepth(2049) == 1 && maxVerifyDepth(2050) == 0 && maxVerifyDepth(2051) == kMaxVerifyRows - 1,
        "maxVerifyDepth clamps across the dense-to-sparse boundary");

  // observeLookup calibrates LookupAcceptance upward on accepted lookup chains and downward on rejected ones,
  // while ignoring matches shorter than kLookupShortest or branches not present in the verify tree.
  {
    LookupAcceptance accUp, accDown, accShort;
    const float baseCand = accUp.rate(64, 0, LookupAgreement::Candidate);
    const float baseAbs = accDown.rate(64, 0, LookupAgreement::Absent);
    TreePolicy pol;
    pol.rows = kMaxVerifyRows - 1;
    pol.leastEstimate = 0.0;
    const VerifyTree treeAgreed = buildVerify(sure, 5, agreed, accUp, pol);
    for (int k = 0; k < 16; ++k) observeLookup(sure, treeAgreed, agreed, agreed.tokens, accUp);
    check(accUp.rate(64, 0, LookupAgreement::Candidate) > baseCand,
          "accepted lookup chains raise the Candidate acceptance rate");

    const VerifyTree treeAbsent = buildVerify(sure, 5, match, accDown, pol);
    const std::vector<uint32_t> wrongFirst{123456u};
    for (int k = 0; k < 16; ++k) observeLookup(sure, treeAbsent, match, wrongFirst, accDown);
    check(accDown.rate(64, 0, LookupAgreement::Absent) < baseAbs, "rejected lookup chains lower the Absent rate");

    LookupMatch tooShort{kLookupShortest - 1, agreed.tokens};
    observeLookup(sure, treeAgreed, tooShort, agreed.tokens, accShort);
    // A short match would count as one of the shortest length.
    check(accShort.rate(kLookupShortest, 0, LookupAgreement::Candidate) ==
              LookupAcceptance().rate(kLookupShortest, 0, LookupAgreement::Candidate),
          "short lookup matches do not mutate LookupAcceptance");
  }

  std::printf("verify_tree_test: %d failed\n", gFails);
  return gFails != 0;
}
