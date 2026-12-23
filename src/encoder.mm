#include "encoder.hpp"

#include <stdexcept>

namespace q4e {

namespace {
uint32_t batchKernel(uint32_t rows) {
  for (uint32_t b : {1u, 2u, 4u, 8u, 16u})
    if (rows <= b) return b;
  throw std::runtime_error("matmul batch above 16 rows");
}
constexpr uint32_t kSimdsPerGroup = 4, kRowsPerSimd = 4;
// The matrix kernels split K until a matmul has about this many simdgroups.
constexpr uint32_t kMmaTargetSimds = 640;

// A weight's name without its block number: "blk.12.ffn_up_exps.weight" is "ffn_up_exps.weight".
std::string weightName(const Weight &w) {
  const std::string &n = w.t->name;
  if (n.rfind("blk.", 0) != 0) return n;
  const size_t dot = n.find('.', 4);
  return dot == std::string::npos ? n : n.substr(dot + 1);
}
} // namespace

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

void Encoder::matmul(const Weight &w, BufView x, BufView y, uint32_t rows, uint32_t xStride, uint32_t yStride,
                     bool round, bool accumulate) {
  MatmulArgs a{};
  a.K = w.K;
  a.N = w.N;
  a.rowBytes = w.rowBytes;
  a.batch = rows;
  a.xStride = xStride;
  a.yStride = yStride;
  a.accumulate = accumulate;
  a.round = round;
  if (w.K % 128 != 0) {
    const uint32_t L = std::min(32u, w.K / 32), G = 32 / L;
    const uint32_t perGroup = kRowsPerSimd * G * kSimdsPerGroup;
    const std::string kernel = "matmul_" + std::to_string(uint32_t(w.t->type)) + "_" + std::to_string(batchKernel(rows));
    bind(kernel, {w.view, x, y}, &a, sizeof a);
    [enc_ dispatchThreadgroups:MTLSizeMake((w.N + perGroup - 1) / perGroup, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32 * kSimdsPerGroup, 1, 1)];
    profiled(kernel + " " + weightName(w));
    return;
  }
  if (rows > 16) throw std::runtime_error("matmul batch above 16 rows");
  // The split depends on the matrix's shape alone, so a row's result does not depend on the batch.
  const uint32_t simds = (w.N + 7) / 8, slices = w.K / 128;
  uint32_t splits = 1;
  while (splits * 2 <= slices && simds * splits * 2 <= kMmaTargetSimds) splits *= 2;
  const std::string kernel = "mma_" + std::to_string(uint32_t(w.t->type)) + (rows <= 8 ? "_1" : "_2");
  const std::string key = kernel + " " + weightName(w);
  const MTLSize grid = MTLSizeMake((simds + 3) / 4, splits, 1), group = MTLSizeMake(32 * kSimdsPerGroup, 1, 1);
  if (splits == 1) {
    bind(kernel, {w.view, x, y}, &a, sizeof a);
    [enc_ dispatchThreadgroups:grid threadsPerThreadgroup:group];
    profiled(key);
    return;
  }
  BufView partials = gpu_.partials();
  if (uint64_t(splits) * 16 * w.N * sizeof(float) > Gpu::kPartialBytes)
    throw std::runtime_error("matmul partial sums exceed their scratch: " + w.t->name);
  MatmulArgs p = a;
  p.kSlices = (slices + splits - 1) / splits;
  p.partStride = uint64_t(16) * w.N;
  p.yStride = w.N;
  bind(kernel, {w.view, x, partials}, &p, sizeof p);
  [enc_ dispatchThreadgroups:grid threadsPerThreadgroup:group];
  profiled(key);
  MatmulArgs r = a;
  r.splits = splits;
  r.partStride = p.partStride;
  bind("mma_reduce", {partials, y}, &r, sizeof r);
  [enc_ dispatchThreads:MTLSizeMake(w.N, rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  profiled("mma_reduce " + weightName(w));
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
