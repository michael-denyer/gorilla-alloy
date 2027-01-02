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

// Packed IQ2_S and IQ2_XS grids: 8 halfs (16 bytes = 1 RGBA32Uint texel) per entry for 1 texture read instead of 2.
static id<MTLTexture> makeGrids2(id<MTLDevice> device) {
  std::vector<__fp16> values(kIqGrid2Texels * 8);
  static_assert(kIqGrid2Iq2Xs * 8 == sizeof kIQ2SGrid &&
                (kIqGrid2Texels - kIqGrid2Iq2Xs) * 8 == sizeof kIQ2XSGrid);
  const auto *sBytes = reinterpret_cast<const uint8_t *>(kIQ2SGrid);
  const auto *xsBytes = reinterpret_cast<const uint8_t *>(kIQ2XSGrid);
  std::copy(sBytes, sBytes + sizeof kIQ2SGrid, values.begin() + kIqGrid2Iq2S * 8);
  std::copy(xsBytes, xsBytes + sizeof kIQ2XSGrid, values.begin() + kIqGrid2Iq2Xs * 8);
  constexpr NSUInteger rows = kIqGrid2Texels / kIqGridWidth;
  MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint
                                                                               width:kIqGridWidth
                                                                              height:rows
                                                                           mipmapped:NO];
  d.storageMode = MTLStorageModeShared;
  id<MTLTexture> t = [device newTextureWithDescriptor:d];
  if (!t) throw std::runtime_error("packed grid texture allocation failed");
  [t replaceRegion:MTLRegionMake2D(0, 0, kIqGridWidth, rows)
       mipmapLevel:0
         withBytes:values.data()
       bytesPerRow:kIqGridWidth * 8 * sizeof(__fp16)];
  return t;
}

Gpu::Gpu(const std::string &metallibPath) {
  device_ = MTLCreateSystemDefaultDevice();
  if (!device_) throw std::runtime_error("no Metal device");
  queue_ = [device_ newCommandQueue];
  NSError *err = nil;
  NSString *nsPath = [NSString stringWithUTF8String:metallibPath.c_str()];
  if (!nsPath) throw std::runtime_error("invalid UTF-8 metallib path: " + metallibPath);
  NSURL *url = [NSURL fileURLWithPath:nsPath];
  library_ = [device_ newLibraryWithURL:url error:&err];
  if (!library_)
    throw std::runtime_error("cannot load " + metallibPath + ": " + (err.localizedDescription.UTF8String ?: "unknown error"));
  grids_ = makeGrids(device_);
  grids2_ = makeGrids2(device_);
  residency_ = [device_ newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
  if (!residency_)
    throw std::runtime_error(std::string("no residency set: ") + (err.localizedDescription.UTF8String ?: "unknown error"));
  [residency_ addAllocation:grids_];
  [residency_ addAllocation:grids2_];
  residencyDirty_ = true;
  [(id<MTLCommandQueue>)queue_ addResidencySet:residency_];
}

Gpu::~Gpu() = default;

void Gpu::ensureResident() {
  if (!residencyDirty_) return;
  [residency_ commit];
  residencyDirty_ = false;
}

void Gpu::untrack(BufView view) {
  if (!view.buffer) return;
  [residency_ removeAllocation:view.buffer];
  residencyDirty_ = true;
}

id Gpu::own(id buffer) {
  if (!buffer) throw std::runtime_error("GPU buffer allocation failed");
  [residency_ addAllocation:buffer];
  residencyDirty_ = true;
  return buffer;
}

BufView Gpu::wrap(void *base, uint64_t bytes) {
  const uint64_t len = (bytes + kPage - 1) / kPage * kPage;
  id<MTLBuffer> b = own([device_ newBufferWithBytesNoCopy:base
                                                   length:len
                                                  options:MTLResourceStorageModeShared |
                                                          MTLResourceHazardTrackingModeUntracked
                                              deallocator:nil]);
  return {b, 0, static_cast<uint8_t *>(base), bytes};
}

BufView Gpu::view(const void *data, uint64_t bytes, const char *label) {
  if (bytes < (1u << 20)) {
    BufView out = alloc(bytes, label);
    std::memcpy(out.host, data, bytes);
    return out;
  }
  const uint64_t pad = reinterpret_cast<uintptr_t>(data) % kPage;
  const BufView pages = wrap(const_cast<void *>(static_cast<const void *>(static_cast<const uint8_t *>(data) - pad)),
                             bytes + pad);
  return pages.slice(pad, bytes);
}

BufView Gpu::alloc(uint64_t bytes, const char *label) {
  const BufView v = allocScratch(bytes, label);
  std::memset(v.host, 0, [v.buffer length]);
  return v;
}

BufView Gpu::allocScratch(uint64_t bytes, const char *label) {
  const uint64_t len = std::max<uint64_t>(bytes, 16);
  id<MTLBuffer> b = own([device_ newBufferWithLength:len options:MTLResourceStorageModeShared]);
  if (label)
    if (NSString *nsLabel = [NSString stringWithUTF8String:label]) b.label = nsLabel;
  allocated_ += b.length;
  return {b, 0, static_cast<uint8_t *>(b.contents), bytes};
}

static NSUInteger bytesOf(BufView v) {
  const NSUInteger cap = [(id<MTLBuffer>)v.buffer length];
  if (!v.bytes || v.offset > cap || v.bytes > cap - v.offset)
    throw std::runtime_error("BufView has zero or out-of-bounds byte length");
  return NSUInteger(v.bytes);
}

std::vector<BufView> Gpu::allocLike(const std::vector<BufView> &views, const char *label) {
  std::vector<BufView> made;
  for (const BufView &v : views) made.push_back(allocScratch(bytesOf(v), label));
  return made;
}

void Gpu::blit(const std::function<void(id<MTLBlitCommandEncoder>)> &encode) {
  @autoreleasepool {
    ensureResident();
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
  if (from.size() != to.size()) throw std::runtime_error("Gpu::copy size mismatch");
  for (size_t i = 0; i < from.size(); ++i) {
    if (bytesOf(from[i]) > bytesOf(to[i])) throw std::runtime_error("Gpu::copy destination smaller than source");
  }
  blit([&](id<MTLBlitCommandEncoder> enc) {
    for (size_t i = 0; i < from.size(); ++i) {
      [enc copyFromBuffer:from[i].buffer
             sourceOffset:from[i].offset
                 toBuffer:to[i].buffer
        destinationOffset:to[i].offset
                     size:bytesOf(from[i])];
    }
  });
}

void Gpu::zero(const std::vector<BufView> &to) {
  blit([&](id<MTLBlitCommandEncoder> enc) {
    for (const BufView &v : to) [enc fillBuffer:v.buffer range:NSMakeRange(v.offset, bytesOf(v)) value:0];
  });
}

id Gpu::pipeline(const std::string &name) {
  if (auto it = pipelines_.find(name); it != pipelines_.end()) return it->second;
  NSString *nsName = [NSString stringWithUTF8String:name.c_str()];
  if (!nsName) throw std::runtime_error("invalid UTF-8 kernel name: " + name);
  id<MTLFunction> fn = [library_ newFunctionWithName:nsName];
  if (!fn) throw std::runtime_error("no kernel " + name);
  NSError *err = nil;
  id<MTLComputePipelineState> ps = [device_ newComputePipelineStateWithFunction:fn error:&err];
  if (!ps) throw std::runtime_error("pipeline " + name + ": " + (err.localizedDescription.UTF8String ?: "unknown error"));
  pipelines_[name] = ps;
  return ps;
}

void throwIfFailed(id<MTLCommandBuffer> commands) {
  if (commands.error)
    throw std::runtime_error(std::string("GPU command failed: ") +
                             (commands.error.localizedDescription.UTF8String ?: "unknown error"));
}

} // namespace q4e
