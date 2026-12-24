#include "encoder.hpp"

namespace q4e {

Encoder::Encoder(Engine &e) : Encoder(e.gpu()) {}

Encoder::Encoder(Gpu &gpu) : gpu_(gpu) {
  cb_ = [gpu.queue() commandBuffer];
  enc_ = [cb_ computeCommandEncoder];
}

Encoder::~Encoder() {
  if (enc_) [enc_ endEncoding];
}

void Encoder::bind(const std::string &kernel, std::initializer_list<BufView> buffers, const void *bytes,
                   size_t byteCount) {
  [enc_ setComputePipelineState:gpu_.pipeline(kernel)];
  NSUInteger i = 0;
  for (const BufView &b : buffers) {
    if (b.buffer) [enc_ setBuffer:b.buffer offset:b.offset atIndex:i];
    ++i;
  }
  if (bytes) [enc_ setBytes:bytes length:byteCount atIndex:i];
}

void Encoder::profiled(const std::string &key) {
  if (!gpu_.profiling) return;
  [enc_ endEncoding];
  [cb_ commit];
  [cb_ waitUntilCompleted];
  Gpu::KernelTime &t = gpu_.kernelTimes[key];
  ++t.calls;
  t.seconds += cb_.GPUEndTime - cb_.GPUStartTime;
  cb_ = [gpu_.queue() commandBuffer];
  enc_ = [cb_ computeCommandEncoder];
}

void Encoder::dispatch(const std::string &kernel, std::initializer_list<BufView> buffers, MTLSize grid, MTLSize group,
                       const void *bytes, size_t byteCount) {
  bind(kernel, buffers, bytes, byteCount);
  [enc_ dispatchThreadgroups:grid threadsPerThreadgroup:group];
  profiled(kernel);
  if (gpu_.profiling && gpu_.afterDispatch) gpu_.afterDispatch(kernel, buffers, grid);
}

void Encoder::dispatch(const std::string &kernel, std::initializer_list<BufView> buffers, MTLSize grid, MTLSize group,
                       BufView args) {
  [enc_ setBuffer:args.buffer offset:args.offset atIndex:buffers.size()];
  dispatch(kernel, buffers, grid, group);
}

void Encoder::dispatchThreads(const std::string &kernel, std::initializer_list<BufView> buffers, MTLSize threads,
                              MTLSize group, const void *bytes, size_t byteCount) {
  bind(kernel, buffers, bytes, byteCount);
  [enc_ dispatchThreads:threads threadsPerThreadgroup:group];
  profiled(kernel);
}

void Encoder::dispatchIndirect(const std::string &kernel, std::initializer_list<BufView> buffers, BufView indirect,
                               uint64_t indirectOffset, MTLSize group, const void *bytes, size_t byteCount) {
  bind(kernel, buffers, bytes, byteCount);
  [enc_ dispatchThreadgroupsWithIndirectBuffer:indirect.buffer
                          indirectBufferOffset:indirect.offset + indirectOffset
                         threadsPerThreadgroup:group];
  profiled(kernel);
}

void Encoder::moeM2dChained(const MoeNativePlanes &g, const MoeNativePlanes &u, const MoeNativePlanes &d,
                            const MoeNativePlanes &sg, const MoeNativePlanes &su, const MoeNativePlanes &sd,
                            BufView xBf16, BufView actBf16, BufView expOutBf16, BufView groups) {
  const std::string kernel = "moe_m2d_chain_" + std::to_string(g.type) + "_" + std::to_string(u.type) + "_" +
                             std::to_string(d.type) + "_" + std::to_string(sg.type) + "_" +
                             std::to_string(su.type) + "_" + std::to_string(sd.type);
  [enc_ setComputePipelineState:gpu_.pipeline(kernel)];
  [enc_ setBuffer:g.p0.buffer offset:g.p0.offset atIndex:0];
  [enc_ setBuffer:g.p1.buffer offset:g.p1.offset atIndex:1];
  [enc_ setBuffer:g.meta.buffer offset:g.meta.offset atIndex:2];
  [enc_ setBuffer:u.p0.buffer offset:u.p0.offset atIndex:3];
  [enc_ setBuffer:u.p1.buffer offset:u.p1.offset atIndex:4];
  [enc_ setBuffer:u.meta.buffer offset:u.meta.offset atIndex:5];
  [enc_ setBuffer:d.p0.buffer offset:d.p0.offset atIndex:6];
  [enc_ setBuffer:d.p1.buffer offset:d.p1.offset atIndex:7];
  [enc_ setBuffer:d.meta.buffer offset:d.meta.offset atIndex:8];
  [enc_ setBuffer:sg.p0.buffer offset:sg.p0.offset atIndex:9];
  [enc_ setBuffer:sg.p1.buffer offset:sg.p1.offset atIndex:10];
  [enc_ setBuffer:sg.meta.buffer offset:sg.meta.offset atIndex:11];
  [enc_ setBuffer:su.p0.buffer offset:su.p0.offset atIndex:12];
  [enc_ setBuffer:su.p1.buffer offset:su.p1.offset atIndex:13];
  [enc_ setBuffer:su.meta.buffer offset:su.meta.offset atIndex:14];
  [enc_ setBuffer:sd.p0.buffer offset:sd.p0.offset atIndex:15];
  [enc_ setBuffer:sd.p1.buffer offset:sd.p1.offset atIndex:16];
  [enc_ setBuffer:sd.meta.buffer offset:sd.meta.offset atIndex:17];
  [enc_ setBuffer:xBf16.buffer offset:xBf16.offset atIndex:18];
  [enc_ setBuffer:actBf16.buffer offset:actBf16.offset atIndex:19];
  [enc_ setBuffer:expOutBf16.buffer offset:expOutBf16.offset atIndex:20];
  [enc_ setBuffer:groups.buffer offset:groups.offset atIndex:21];
  [enc_ dispatchThreadgroupsWithIndirectBuffer:groups.buffer
                          indirectBufferOffset:groups.offset
                         threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  profiled("moe_m2d_chained");
}

void Encoder::flush() {
  if (gpu_.profiling) return; // every dispatch already runs in its own command buffer
  [enc_ endEncoding];
  [cb_ commit];
  committed_.push_back(cb_);
  cb_ = [gpu_.queue() commandBuffer];
  enc_ = [cb_ computeCommandEncoder];
}

double Encoder::AsyncTicket::wait() const {
  if (buffers.empty()) return 0;
  [buffers.back() waitUntilCompleted];
  for (id<MTLCommandBuffer> cb : buffers) throwIfFailed(cb);
  return buffers.back().GPUEndTime - buffers.front().GPUStartTime;
}

Encoder::AsyncTicket Encoder::commitAsync() {
  [enc_ endEncoding];
  enc_ = nil;
  encodeSeconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
  [cb_ commit];
  committed_.push_back(cb_);
  cb_ = nil;
  AsyncTicket t{std::move(committed_), encodeSeconds_};
  committed_.clear();
  return t;
}

double Encoder::finish() {
  [enc_ endEncoding];
  enc_ = nil;
  encodeSeconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
  [cb_ commit];
  [cb_ waitUntilCompleted];
  committed_.push_back(cb_);
  for (id<MTLCommandBuffer> cb : committed_) throwIfFailed(cb);
  return cb_.GPUEndTime - committed_.front().GPUStartTime;
}

} // namespace q4e
