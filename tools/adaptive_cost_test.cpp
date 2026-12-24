#include "../src/adaptive_cost.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace q4e;

static int gFails = 0;
static void check(bool ok, const char *msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFails;
  }
}

int main() {
  // 1. E(1) == 8 and strictly increasing for T = 1..16.
  check(std::fabs(expectedExpertsPerLayer(1) - 8.0) < 1e-9, "E(1) == 8");
  for (uint32_t T = 2; T <= 16; ++T)
    check(expectedExpertsPerLayer(T) > expectedExpertsPerLayer(T - 1), "E(T) increasing");

  // 2. Discrete _r16 step between T = 8 and T = 9.
  AdaptiveCostParams p;
  p.adaptive = true;
  p.expertCostScale = 0.0f;
  p.rowCostRatio = 0.0f;
  p.r16CostRatio = 0.529f;
  const double c8 = verifyCostAboveBase(p, 8), c9 = verifyCostAboveBase(p, 9);
  check(std::fabs(c8 - 0.0) < 1e-9, "r16 step absent at T=8");
  check(std::fabs(c9 - 0.529) < 1e-6, "r16 step applied at T=9");

  // 3. Trees of size 1, 2, and 16.
  p = AdaptiveCostParams{};
  p.adaptive = true;
  check(selectAdaptiveRows({1.0}, p, p.baseCostRatio, p.rowCostRatio) == 1, "tree size 1");
  check(selectAdaptiveRows({1.0, 0.5}, p, p.baseCostRatio, p.rowCostRatio) == 2, "tree size 2");
  std::vector<double> high16(16, 1.0);
  check(selectAdaptiveRows(high16, p, p.baseCostRatio, p.rowCostRatio) == 16, "tree size 16 all-1.0");

  // 4. minRows edge cases: 0, 15, above tree size, and UINT32_MAX (no wrap).
  std::vector<double> low8(8, 0.0);
  low8[0] = 1.0;
  p.minRows = 0;
  check(selectAdaptiveRows(low8, p, p.baseCostRatio, p.rowCostRatio) == 2, "minRows=0 clamps to T=2");
  p.minRows = 15;
  check(selectAdaptiveRows(low8, p, p.baseCostRatio, p.rowCostRatio) == 8, "minRows>maxT clamps to maxT");
  p.minRows = 15;
  check(selectAdaptiveRows(high16, p, p.baseCostRatio, p.rowCostRatio) == 16, "minRows=15 picks 16");
  p.minRows = 4294967295u;
  check(selectAdaptiveRows(low8, p, p.baseCostRatio, p.rowCostRatio) == 8, "minRows=UINT32_MAX does not wrap");

  // 5. expertCostScale = 0 removes the expert term completely.
  p = AdaptiveCostParams{};
  p.adaptive = true;
  p.expertCostScale = 0.0f;
  p.rowCostRatio = 0.5f;
  p.r16CostRatio = 0.0f;
  check(std::fabs(verifyCostAboveBase(p, 8) - 4.0) < 1e-9, "expertCostScale=0 linear only");

  // 6. Online update fixed point: a sample matching the model leaves base unchanged.
  p = AdaptiveCostParams{};
  p.adaptive = true;
  for (uint32_t T : {1u, 8u, 9u, 16u}) {
    const double base = p.baseCostRatio;
    const double draftSec = 0.0015;
    const double verifySec = (base + verifyCostAboveBase(p, T)) * draftSec;
    const double updated = updateAdaptiveBase(base, p, T, verifySec, draftSec, p.rowCostRatio);
    check(std::fabs(updated - base) < 1e-9, "online fixed point unchanged");
  }

  // 7. Linear model with r16CostRatio=0 vs with cliff at borderline estimate.
  p = AdaptiveCostParams{};
  p.adaptive = true;
  p.baseCostRatio = 9.315f;
  p.rowCostRatio = 0.535f;
  p.expertCostScale = 0.0f;
  p.r16CostRatio = 0.0f;
  std::vector<double> est16(16, 0.0);
  est16[0] = 1.0;
  for (uint32_t i = 1; i < 16; ++i) est16[i] = std::pow(0.85, double(i));
  const uint32_t tNoCliff = selectAdaptiveRows(est16, p, p.baseCostRatio, p.rowCostRatio);
  p.r16CostRatio = 0.529f;
  const uint32_t tWithCliff = selectAdaptiveRows(est16, p, p.baseCostRatio, p.rowCostRatio);
  check(tNoCliff > tWithCliff, "r16 cliff lowers chosen T on borderline tree");

  if (gFails == 0) std::printf("adaptive_cost_test: 0 failed\n");
  return gFails ? 1 : 0;
}
