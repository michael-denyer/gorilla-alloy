#include "encoder.hpp"

namespace q4e {

Encoder::Encoder(Engine &e) : Encoder(e.gpu()) {}

Encoder::Encoder(Gpu &gpu) : gpu_(gpu) { open(); }

void Encoder::open() {
  gpu_.ensureResident();
  cb_ = [gpu_.queue() commandBuffer];
  enc_ = [cb_ computeCommandEncoder];
  [enc_ setTexture:gpu_.grids() atIndex:0];
  [enc_ setTexture:gpu_.grids2() atIndex:1];
}

Encoder::~Encoder() {
  if (enc_) [enc_ endEncoding];
}

void Encoder::bind(const std::string &kernel, std::initializer_list<BufView> buffers, const void *bytes,
                   size_t byteCount) {
  [enc_ setComputePipelineState:gpu_.pipeline(kernel)];
  NSUInteger i = 0;
  for (const BufView &b : buffers) {
    if (!b.buffer) throw std::invalid_argument("Encoder::bind received a nil buffer for " + kernel);
    [enc_ setBuffer:b.buffer offset:b.offset atIndex:i];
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
  open();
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

void Encoder::moeM2dChained(const Weight &g, const Weight &u, const Weight &d,
                            const Weight &sg, const Weight &su, const Weight &sd,
                            BufView xBf16, BufView actBf16, BufView expOutBf16, BufView groups) {
  const auto ty = [](const Weight &w) { return std::to_string(uint32_t(w.t->type)); };
  const std::string kernel = "moe_m2d_chain_" + ty(g) + "_" + ty(u) + "_" + ty(d) + "_" +
                             ty(sg) + "_" + ty(su) + "_" + ty(sd);
  [enc_ setComputePipelineState:gpu_.pipeline(kernel)];
  NSUInteger idx = 0;
  for (const Weight *w : {&g, &u, &d, &sg, &su, &sd}) {
    const BufView p0 = w->m2d.p0(), p1 = w->m2d.p1(), meta = w->m2d.meta();
    [enc_ setBuffer:p0.buffer offset:p0.offset atIndex:idx++];
    [enc_ setBuffer:p1.buffer offset:p1.offset atIndex:idx++];
    [enc_ setBuffer:meta.buffer offset:meta.offset atIndex:idx++];
  }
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
  open();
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
