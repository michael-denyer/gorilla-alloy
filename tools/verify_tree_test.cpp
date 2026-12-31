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
  }

  // A draft that is certain gives one chain of its best tokens, whether or not the policy builds a tree.
  Lattice sure = randomLattice(rng, 0.f);
  for (auto &logits : sure.logits) logits[3] = 50.f;
  for (const uint32_t rows : {0u, 7u}) {
    TreePolicy policy;
    policy.rows = rows;
    const VerifyTree t = buildVerify(sure, 5, {}, acceptance, policy);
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

  // Only an adaptive policy cuts rows, and what is left is the start of the tree.
  VerifyTree cut = both;
  trimTree(cut, wide, 1e-3);
  check(cut.tokens == both.tokens, "a fixed policy keeps every row");
  wide.cost.adaptive = true;
  wide.cost.rowCostRatio = 100.f;
  trimTree(cut, wide, 1e-3);
  check(cut.tokens.size() < both.tokens.size() && std::equal(cut.tokens.begin(), cut.tokens.end(), both.tokens.begin()),
        "costly rows are cut from the end");
  checkShape(cut, 5, wide.rows);

  wide.rows = 0;
  VerifyTree chain = buildVerify(sure, 5, {}, acceptance, wide);
  trimTree(chain, wide, 1e-3);
  check(chain.tokens.size() == 8, "the selector's chain is never cut");

  wide.rows = kMaxVerifyRows;
  bool refused = false;
  try {
    buildVerify(sure, 5, {}, acceptance, wide);
  } catch (const std::runtime_error &) {
    refused = true;
  }
  check(refused, "a tree larger than a step is refused");

  std::printf("verify_tree_test: %d failed\n", gFails);
  return gFails != 0;
}
