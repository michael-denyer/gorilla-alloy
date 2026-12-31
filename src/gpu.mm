#include "gpu.hpp"

#include "kernel_args.h"
#include "quant_tables.h"

#include <stdexcept>

namespace q4e {

// The IQ grids as a texture: at eight rows the routed experts take 232 us a layer with constant tables, 202 with this.
static id<MTLTexture> makeGrids(id<MTLDevice> device) {
  std::vector<__fp16> values(kIqGridTexels * 4);
  const auto put = [&](uint32_t texel, const auto &grid) {
    const auto *bytes = reinterpret_cast<const uint8_t *>(grid);
    std::copy(bytes, bytes + sizeof grid, values.begin() + texel * 4);
  };
  static_assert(kIqGridIq2Xs * 4 == sizeof kIQ2SGrid && (kIqGridIq3S - kIqGridIq2Xs) * 4 == sizeof kIQ2XSGrid &&
                (kIqGridIq3Xxs - kIqGridIq3S) * 4 == sizeof kIQ3SGrid &&
                (kIqGridTexels - kIqGridIq3Xxs) * 4 == sizeof kIQ3XXSGrid);
  put(kIqGridIq2S, kIQ2SGrid);
  put(kIqGridIq2Xs, kIQ2XSGrid);
  put(kIqGridIq3S, kIQ3SGrid);
  put(kIqGridIq3Xxs, kIQ3XXSGrid);
  constexpr NSUInteger rows = kIqGridTexels / kIqGridWidth;
  MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                               width:kIqGridWidth
                                                                              height:rows
                                                                           mipmapped:NO];
  d.storageMode = MTLStorageModeShared;
  id<MTLTexture> t = [device newTextureWithDescriptor:d];
  if (!t) throw std::runtime_error("grid texture allocation failed");
  [t replaceRegion:MTLRegionMake2D(0, 0, kIqGridWidth, rows)
       mipmapLevel:0
         withBytes:values.data()
       bytesPerRow:kIqGridWidth * 4 * sizeof(__fp16)];
  return t;
}

Gpu::Gpu(const std::string &metallibPath) {
  device_ = MTLCreateSystemDefaultDevice();
  if (!device_) throw std::runtime_error("no Metal device");
  queue_ = [device_ newCommandQueue];
  NSError *err = nil;
  NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallibPath.c_str()]];
  library_ = [device_ newLibraryWithURL:url error:&err];
  if (!library_) throw std::runtime_error("cannot load " + metallibPath + ": " + err.localizedDescription.UTF8String);
  grids_ = makeGrids(device_);
  residency_ = [device_ newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
  if (!residency_) throw std::runtime_error(std::string("no residency set: ") + err.localizedDescription.UTF8String);
  [(id<MTLCommandQueue>)queue_ addResidencySet:residency_];
}

Gpu::~Gpu() = default;

id Gpu::own(id buffer) {
  if (!buffer) throw std::runtime_error("GPU buffer allocation failed");
  [residency_ addAllocation:buffer];
  [residency_ commit];
  return buffer;
}

BufView Gpu::wrap(void *base, uint64_t bytes) {
  id<MTLBuffer> b = own([device_ newBufferWithBytesNoCopy:base
                                                   length:(bytes + kPage - 1) / kPage * kPage
                                                  options:MTLResourceStorageModeShared |
                                                          MTLResourceHazardTrackingModeUntracked
                                              deallocator:nil]);
  return {b, 0, static_cast<uint8_t *>(base)};
}

BufView Gpu::alloc(uint64_t bytes, const char *label) {
  const BufView v = allocScratch(bytes, label);
  std::memset(v.host, 0, [v.buffer length]);
  return v;
}

BufView Gpu::allocScratch(uint64_t bytes, const char *label) {
  id<MTLBuffer> b =
      own([device_ newBufferWithLength:std::max<uint64_t>(bytes, 16) options:MTLResourceStorageModeShared]);
  if (label) b.label = [NSString stringWithUTF8String:label];
  allocated_ += b.length;
  return {b, 0, static_cast<uint8_t *>(b.contents)};
}

static NSUInteger bytesOf(BufView v) { return [(id<MTLBuffer>)v.buffer length] - v.offset; }

std::vector<BufView> Gpu::allocLike(const std::vector<BufView> &views, const char *label) {
  std::vector<BufView> made;
  for (const BufView &v : views) made.push_back(allocScratch(bytesOf(v), label));
  return made;
}

void Gpu::blit(const std::function<void(id<MTLBlitCommandEncoder>)> &encode) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
    id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
    encode(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    throwIfFailed(cb);
  }
}

void Gpu::copy(const std::vector<BufView> &from, const std::vector<BufView> &to) {
  blit([&](id<MTLBlitCommandEncoder> enc) {
    for (size_t i = 0; i < from.size(); ++i)
      [enc copyFromBuffer:from[i].buffer
             sourceOffset:from[i].offset
                 toBuffer:to.at(i).buffer
        destinationOffset:to[i].offset
                     size:bytesOf(from[i])];
  });
}

void Gpu::zero(const std::vector<BufView> &to) {
  blit([&](id<MTLBlitCommandEncoder> enc) {
    for (const BufView &v : to) [enc fillBuffer:v.buffer range:NSMakeRange(v.offset, bytesOf(v)) value:0];
  });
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
