#pragma once

#include "engine.hpp"

#include <chrono>
#include <initializer_list>
#include <string>
#include <vector>

namespace q4e {

// Compute encoders on one queue with helpers for the engine's kernels.
// Dispatches run in order (serial encoders, command buffers committed in
// order on tracked buffers), each seeing the previous one's writes.
class Encoder {
public:
  explicit Encoder(Engine &e);
  explicit Encoder(Gpu &gpu);
  ~Encoder();

  // Y[b][n] (+)= W[n] . X[b], b < rows. X and Y are F32 with the given strides;
  // round stores bf16-rounded values.
  void matmul(const Weight &w, BufView x, BufView y, uint32_t rows, uint32_t xStride, uint32_t yStride,
              bool round, bool accumulate = false);
  // Slot s: Y[s] = W[expert ids[s]] . X[s / slotsPerX] (or X[s] when xPerSlot), rounded to bf16.
  // Slots whose id is past the tensor's experts are skipped.
  void matmulExperts(const Weight &w, BufView x, BufView y, BufView ids, uint32_t slots, uint32_t xStride,
                     uint32_t yStride, bool xPerSlot, uint32_t slotsPerX);
  // The same with the slots grouped by expert (moe_group's `groups`), each
  // expert's weights read once for all the rows routed to it.
  void matmulGrouped(const Weight &w, BufView x, BufView y, BufView groups, uint32_t rows, uint32_t xStride,
                     uint32_t yStride, bool xPerSlot, uint32_t slotsPerX);
  void fusedGateUpQ4(const ExpertQ4 &g, const ExpertQ4 &u, BufView x, BufView act, BufView groups, uint32_t rows,
                     uint32_t xStride, uint32_t yStride, uint32_t slotsPerX);
  void downQ4(const ExpertQ4 &d, BufView x, BufView y, BufView groups, uint32_t rows, uint32_t xStride,
              uint32_t yStride, bool xPerSlot, uint32_t slotsPerX);
  void moeM2dChained(const MoeNativePlanes &g, const MoeNativePlanes &u, const MoeNativePlanes &d,
                     const MoeNativePlanes &sg, const MoeNativePlanes &su, const MoeNativePlanes &sd,
                     BufView xBf16, BufView actBf16, BufView expOutBf16, BufView groups);

  // Generic dispatch: buffers bound at indices 0.., bytes after them.
  void dispatch(const std::string &kernel, std::initializer_list<BufView> buffers, MTLSize grid, MTLSize group,
                const void *bytes = nullptr, size_t byteCount = 0);
  void dispatchThreads(const std::string &kernel, std::initializer_list<BufView> buffers, MTLSize threads,
                       MTLSize group, const void *bytes = nullptr, size_t byteCount = 0);
  void dispatchIndirect(const std::string &kernel, std::initializer_list<BufView> buffers, BufView indirect,
                        uint64_t indirectOffset, MTLSize group, const void *bytes = nullptr, size_t byteCount = 0);

  // Commits what is encoded so far without waiting, so the GPU starts on it
  // while the rest is encoded.
  void flush();
  // Commits and waits; returns GPU seconds from the first command buffer's start to the last's end.
  double finish();
  // Handle to an asynchronously committed command buffer sequence.
  struct AsyncTicket {
    std::vector<id<MTLCommandBuffer>> buffers;
    double encodeSeconds = 0;
    bool valid() const { return !buffers.empty(); }
    double wait() const;
  };
  // Ends encoding and commits without waiting; caller must call ticket.wait().
  AsyncTicket commitAsync();
  // CPU seconds from construction to the last commit in finish() or commitAsync().
  double encodeSeconds() const { return encodeSeconds_; }
  id<MTLCommandBuffer> commandBuffer() const { return cb_; }

private:
  void bind(const std::string &kernel, std::initializer_list<BufView> buffers, const void *bytes, size_t byteCount);
  // After each dispatch: while the Gpu profiles, runs it alone and records its time.
  void profiled(const std::string &key);
  Gpu &gpu_;
  id<MTLCommandBuffer> cb_;
  std::vector<id<MTLCommandBuffer>> committed_; // in commit order; the last is cb_ once finish() commits it
  id<MTLComputeCommandEncoder> enc_;
  std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
  double encodeSeconds_ = 0;
};

} // namespace q4e
