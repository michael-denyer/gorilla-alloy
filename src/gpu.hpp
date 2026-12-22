#pragma once

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#import <Metal/Metal.h>

namespace q4e {

// A view of GPU-visible memory: a buffer and a byte offset into it.
struct BufView {
  id buffer = nullptr; // id<MTLBuffer>
  uint64_t offset = 0;
  uint8_t *host = nullptr; // CPU address of offset (unified memory)
};

class Gpu {
public:
  explicit Gpu(const std::string &metallibPath);
  ~Gpu();

  // Wraps an existing page-aligned host range without copying.
  BufView wrap(void *base, uint64_t bytes);
  // A new shared-storage buffer, zeroed.
  BufView alloc(uint64_t bytes, const char *label = nullptr);
  // A new shared-storage buffer without CPU zero-fill (for scratch overwritten before read).
  BufView allocScratch(uint64_t bytes, const char *label = nullptr);

  id pipeline(const std::string &name); // id<MTLComputePipelineState>
  id device() const { return device_; }
  id queue() const { return queue_; }
  uint64_t allocatedBytes() const { return allocated_; }
  // Scratch for split matmuls' partial sums (Encoder::matmul), allocated on first use.
  static constexpr uint64_t kPartialBytes = 1 << 20;
  BufView partials();

  // While profiling, every Encoder dispatch runs in a command buffer of its
  // own and adds its GPU time to kernelTimes, under its kernel's name (and a
  // matmul's weight, without the block number).
  struct KernelTime {
    uint64_t calls = 0;
    double seconds = 0;
  };
  bool profiling = false;
  // While profiling: called after each Encoder::dispatch has run, for tests that look at or change its buffers.
  std::function<void(const std::string &kernel, std::initializer_list<BufView> buffers, MTLSize grid)> afterDispatch;
  std::map<std::string, KernelTime> kernelTimes;

private:
  id device_ = nullptr;
  id queue_ = nullptr;
  id library_ = nullptr;
  std::unordered_map<std::string, id> pipelines_;
  std::vector<id> owned_;
  uint64_t allocated_ = 0;
  BufView partials_;
};

// Throws if the GPU reported an error for a command buffer that has completed.
void throwIfFailed(id<MTLCommandBuffer> commands);

} // namespace q4e
