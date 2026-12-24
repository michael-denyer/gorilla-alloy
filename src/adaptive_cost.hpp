#pragma once

#include <cstdint>
#include <vector>

namespace q4e {

struct AdaptiveCostParams {
  bool adaptive = false;
  uint32_t minRows = 2;             // minimum draft rows when adaptive (T >= minRows + 1)
  float baseCostRatio = 7.08f;      // fixed verify cost / draft time (from quieter in-place T=8 v/d=11.99)
  float rowCostRatio = 0.0f;        // optional linear per-row verify cost / draft time (adds to expertCostScale)
  float draftOverheadRatio = 1.17f; // draft + tree + host overhead / draft time
  float expertCostScale = 0.1585f;  // marginal cost per distinct expert / draft time, including per-row compute
  float r16CostRatio = 0.529f;      // extra step cost / draft time when T > 8 enters _r16 kernels
};

// Predicts expected distinct routed experts per layer for T verify rows (fit to
// 12 interleaved M5 Pro measurements in T=1..16: E(1)=8.0, E(8)=31.5, E(12)=40.0, E(16)=46.4).
double expectedExpertsPerLayer(uint32_t verifyRows);

// Verify step cost above baseCostRatio, in units of draft time.
double verifyCostAboveBase(const AdaptiveCostParams &params, uint32_t verifyRows);

// Selects the prefix size T* in [minRows+1 .. estimates.size()] maximizing
// expected tokens/cycle divided by priced step cost.
uint32_t selectAdaptiveRows(const std::vector<double> &estimates, const AdaptiveCostParams &params,
                            double baseCostRatio);

// EMA update of adaptiveBase from a measured verifyGpu / draft ratio; returns updated base.
// When `accepted` is non-null, sets *accepted to whether the sample passed the bounds checks.
double updateAdaptiveBase(double currentBase, const AdaptiveCostParams &params, uint32_t verifyRows,
                          double verifyGpuSec, double draftSec, bool *accepted = nullptr);

} // namespace q4e
