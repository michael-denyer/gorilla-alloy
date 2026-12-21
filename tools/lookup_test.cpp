// lookupChain against the definition in tools/spec_replay.py's lookup(),
// written out as a search over every suffix length and start, on random
// histories over small vocabularies (so suffixes recur often).
#include "../src/lookup.hpp"

#include <algorithm>
#include <cstdio>
#include <random>

using q4e::LookupMatch;

LookupMatch byDefinition(const std::vector<uint32_t> &h, uint32_t depth) {
  const long end = long(h.size());
  for (long length = std::min<long>(q4e::kLookupLongest, end - 1); length >= long(q4e::kLookupShortest); --length)
    for (long start = end - length - 1; start >= 0; --start)
      if (std::equal(h.begin() + start, h.begin() + start + length, h.begin() + end - length)) {
        const long from = start + length;
        return {uint32_t(length), {h.begin() + from, h.begin() + std::min(end, from + long(depth))}};
      }
  return {};
}

int main() {
  std::mt19937 rng(7);
  int failures = 0, matched = 0, cases = 0;
  for (uint32_t vocab : {1u, 2u, 3u, 5u, 40u})
    for (int trial = 0; trial < 400; ++trial) {
      std::vector<uint32_t> h(rng() % 300);
      for (auto &t : h) t = rng() % vocab;
      // Long repeats, so matches reach kLookupLongest.
      if (trial % 3 == 0 && h.size() > 150) std::copy_n(h.begin(), 100, h.end() - 100);
      for (uint32_t depth : {0u, 1u, 15u}) {
        const LookupMatch got = q4e::lookupChain(h, depth), want = byDefinition(h, depth);
        ++cases;
        matched += want.length > 0;
        if (got.length != want.length || got.tokens != want.tokens) {
          if (++failures <= 5)
            std::printf("vocab %u, %zu tokens, depth %u: length %u (want %u), %zu tokens (want %zu)\n", vocab,
                        h.size(), depth, got.length, want.length, got.tokens.size(), want.tokens.size());
        }
      }
    }
  std::printf("%d cases (%d with a match): %d failed\n", cases, matched, failures);
  return failures != 0;
}
