#pragma once

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#import <Metal/Metal.h>

namespace q4e {

// A view of GPU-visible memory: a buffer, a byte offset into it, and its byte length.
struct BufView {
  id buffer = nullptr; // id<MTLBuffer>
  uint64_t offset = 0;
  uint8_t *host = nullptr; // CPU address of offset (unified memory)
  uint64_t bytes = 0;

  BufView slice(uint64_t byteOffset, uint64_t byteCount = UINT64_MAX) const {
    if (byteOffset > bytes) throw std::out_of_range("BufView::slice offset out of range");
    const uint64_t rem = bytes - byteOffset;
    if (byteCount != UINT64_MAX && byteCount > rem) throw std::out_of_range("BufView::slice count out of range");
    return {buffer, offset + byteOffset, host ? host + byteOffset : nullptr, byteCount == UINT64_MAX ? rem : byteCount};
  }
};

class Gpu {
public:
  static constexpr uint64_t kPage = 16384;
  explicit Gpu(const std::string &metallibPath);
  ~Gpu();

  // Wraps an existing page-aligned host range without copying.
  BufView wrap(void *base, uint64_t bytes);
  // GPU memory with a host range's bytes: a copy if under 1 MiB, else its pages wrapped in place.
  BufView view(const void *data, uint64_t bytes, const char *label = nullptr);
  // A new shared-storage buffer, zeroed.
  BufView alloc(uint64_t bytes, const char *label = nullptr);
  // A new shared-storage buffer without CPU zero-fill (for scratch overwritten before read).
  BufView allocScratch(uint64_t bytes, const char *label = nullptr);
  // Commits any newly added allocations to the residency set before GPU work runs.
  void ensureResident();
  // Removes a wrapped allocation from the residency set before its host mapping is released.
  void untrack(BufView view);

  // On the GPU, after all the work committed before: copies each `from` to the `to` at its place, or zeroes each `to`,
  // across each view's `bytes`. Waits.
  void copy(const std::vector<BufView> &from, const std::vector<BufView> &to);
  void zero(const std::vector<BufView> &to);
  // New buffers of the sizes of `views`.
  std::vector<BufView> allocLike(const std::vector<BufView> &views, const char *label);

  id pipeline(const std::string &name); // id<MTLComputePipelineState>
  id device() const { return device_; }
  id queue() const { return queue_; }
  id grids() const { return grids_; } // id<MTLTexture>, laid out as in kernel_args.h
  id grids2() const { return grids2_; } // id<MTLTexture>, RGBA32Uint packed IQ2_S/IQ2_XS pairs
  uint64_t allocatedBytes() const { return allocated_; }

  // While profiling, every Encoder dispatch runs in a command buffer of its
  // own and adds its GPU time to kernelTimes, under its kernel's name.
  struct KernelTime {
    uint64_t calls = 0;
    double seconds = 0;
  };
  bool profiling = false;
  // While profiling: called after each Encoder::dispatch has run, for tests that look at or change its buffers.
  std::function<void(const std::string &kernel, std::initializer_list<BufView> buffers, MTLSize grid)> afterDispatch;
  std::map<std::string, KernelTime> kernelTimes;

private:
  id own(id buffer); // throws if nil
  void blit(const std::function<void(id<MTLBlitCommandEncoder>)> &encode);
  id device_ = nullptr;
  id queue_ = nullptr;
  id library_ = nullptr;
  id grids_ = nullptr;
  id grids2_ = nullptr;
  std::unordered_map<std::string, id> pipelines_;
  id residency_ = nullptr; // id<MTLResidencySet> of every buffer: without it, the first reply after a few idle seconds
                           // waits half a second and more while the weights become resident again
  bool residencyDirty_ = false;
  uint64_t allocated_ = 0;
};

// Throws if the GPU reported an error for a command buffer that has completed.
void throwIfFailed(id<MTLCommandBuffer> commands);

} // namespace q4e
