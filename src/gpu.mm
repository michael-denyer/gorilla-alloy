#include "gpu.hpp"

#include <stdexcept>

namespace q4e {

Gpu::Gpu(const std::string &metallibPath) {
  device_ = MTLCreateSystemDefaultDevice();
  if (!device_) throw std::runtime_error("no Metal device");
  queue_ = [device_ newCommandQueue];
  NSError *err = nil;
  NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallibPath.c_str()]];
  library_ = [device_ newLibraryWithURL:url error:&err];
  if (!library_) throw std::runtime_error("cannot load " + metallibPath + ": " + err.localizedDescription.UTF8String);
}

Gpu::~Gpu() = default;

BufView Gpu::wrap(void *base, uint64_t bytes) {
  const uint64_t page = 16384;
  const uint64_t len = (bytes + page - 1) / page * page;
  id<MTLBuffer> b = [device_ newBufferWithBytesNoCopy:base
                                               length:len
                                              options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                          deallocator:nil];
  if (!b) throw std::runtime_error("newBufferWithBytesNoCopy failed");
  owned_.push_back(b);
  return {b, 0, static_cast<uint8_t *>(base)};
}

BufView Gpu::partials() {
  if (!partials_.buffer) partials_ = alloc(kPartialBytes, "matmul partial sums");
  return partials_;
}

BufView Gpu::alloc(uint64_t bytes, const char *label) {
  id<MTLBuffer> b = [device_ newBufferWithLength:std::max<uint64_t>(bytes, 16) options:MTLResourceStorageModeShared];
  if (!b) throw std::runtime_error("buffer allocation failed");
  if (label) b.label = [NSString stringWithUTF8String:label];
  std::memset(b.contents, 0, b.length);
  owned_.push_back(b);
  allocated_ += b.length;
  return {b, 0, static_cast<uint8_t *>(b.contents)};
}

BufView Gpu::allocScratch(uint64_t bytes, const char *label) {
  id<MTLBuffer> b = [device_ newBufferWithLength:std::max<uint64_t>(bytes, 16) options:MTLResourceStorageModeShared];
  if (!b) throw std::runtime_error("buffer allocation failed");
  if (label) b.label = [NSString stringWithUTF8String:label];
  owned_.push_back(b);
  allocated_ += b.length;
  return {b, 0, static_cast<uint8_t *>(b.contents)};
}

id Gpu::pipeline(const std::string &name) {
  if (auto it = pipelines_.find(name); it != pipelines_.end()) return it->second;
  id<MTLFunction> fn = [library_ newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
  if (!fn) throw std::runtime_error("no kernel " + name);
  NSError *err = nil;
  id<MTLComputePipelineState> ps = [device_ newComputePipelineStateWithFunction:fn error:&err];
  if (!ps) throw std::runtime_error("pipeline " + name + ": " + err.localizedDescription.UTF8String);
  pipelines_[name] = ps;
  return ps;
}

void throwIfFailed(id<MTLCommandBuffer> commands) {
  if (commands.error)
    throw std::runtime_error(std::string("GPU command failed: ") + commands.error.localizedDescription.UTF8String);
}

} // namespace q4e
