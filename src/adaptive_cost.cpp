#include "adaptive_cost.hpp"

#include <algorithm>
#include <cmath>

namespace q4e {

double expectedExpertsPerLayer(uint32_t verifyRows) {
  // Smooth coupon-collector fit: 256 * (1 - (1 - 8/256)^(T^alpha)), calibrated to
  // 12 interleaved T=1..16 measurements (RMS 0.73 experts; E(1)=8.0, E(8)=31.0 vs 31.5, E(16)=47.6 vs 46.4).
  if (verifyRows <= 1) return 8.0;
  constexpr double kAlpha = 0.674;
  const double eff = std::pow(double(verifyRows), kAlpha);
  return 256.0 * (1.0 - std::pow(1.0 - 8.0 / 256.0, eff));
}

double verifyCostAboveBase(const AdaptiveCostParams &params, uint32_t verifyRows) {
  const double expCost =
      params.expertCostScale > 0.0f ? double(params.expertCostScale) * expectedExpertsPerLayer(verifyRows) : 0.0;
  const double r16Cost = (verifyRows > 8u) ? double(params.r16CostRatio) : 0.0;
  return double(params.rowCostRatio) * double(verifyRows) + expCost + r16Cost;
}

uint32_t selectAdaptiveRows(const std::vector<double> &estimates, const AdaptiveCostParams &params,
                            double baseCostRatio, double rowCostRatio) {
  const uint32_t maxT = uint32_t(estimates.size());
  if (!params.adaptive || maxT <= 2) return maxT;
  const uint64_t rawMinT = uint64_t(params.minRows) + 1u;
  const uint32_t minT = uint32_t(std::min<uint64_t>(maxT, std::max<uint64_t>(2u, rawMinT)));
  AdaptiveCostParams eff = params;
  eff.rowCostRatio = float(rowCostRatio);
  double cumYield = 0.0;
  for (uint32_t r = 0; r < minT - 1; ++r) cumYield += estimates[r];
  uint32_t bestT = minT;
  double bestScore = -1.0;
  for (uint32_t T = minT; T <= maxT; ++T) {
    cumYield += estimates[T - 1];
    const double cost = double(params.draftOverheadRatio) + baseCostRatio + verifyCostAboveBase(eff, T);
    const double score = cost > 0.0 ? (cumYield / cost) : 0.0;
    if (score > bestScore) {
      bestScore = score;
      bestT = T;
    }
  }
  return bestT;
}

double updateAdaptiveBase(double currentBase, const AdaptiveCostParams &params, uint32_t verifyRows,
                          double verifyGpuSec, double draftSec, double rowCostRatio) {
  if (!params.adaptive || !(draftSec > 1e-5) || !(verifyGpuSec > 1e-4)) return currentBase;
  const double ratio = verifyGpuSec / draftSec;
  if (ratio < 3.0 || ratio > 40.0) return currentBase;
  AdaptiveCostParams eff = params;
  eff.rowCostRatio = float(rowCostRatio);
  const double sampleBase = ratio - verifyCostAboveBase(eff, verifyRows);
  if (sampleBase > 2.0 && sampleBase < 30.0) return 0.85 * currentBase + 0.15 * sampleBase;
  return currentBase;
}

} // namespace q4e
