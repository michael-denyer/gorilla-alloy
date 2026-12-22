#include "encoder.hpp"

#include <cstdlib>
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

bool envFlag(const char *name) {
  const char *v = std::getenv(name);
  return v && v[0] == '1';
}

// Q4E_VECTOR_MATMUL=1 runs every matmul on the per-vector kernels (for comparisons).
bool vectorMatmul() {
  static const bool on = envFlag("Q4E_VECTOR_MATMUL");
  return on;
}

// Q4E_VECTOR_EXPERTS=1 runs the routed experts on the per-vector kernels.
bool vectorExperts() {
  static const bool on = envFlag("Q4E_VECTOR_EXPERTS");
  return on;
}

// Q4E_FMA_EXPERTS=0 falls back to mma_grouped for A/B timing against fma_grouped_orig.
bool fmaExperts() {
  static const bool on = []() {
    const char *v = std::getenv("Q4E_FMA_EXPERTS");
    return !(v && v[0] == '0');
  }();
  return on;
}

bool isIqExpertType(GgmlType t) {
  return t == GgmlType::IQ2_XS || t == GgmlType::IQ2_S || t == GgmlType::IQ3_XXS || t == GgmlType::IQ3_S;
}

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
  if (w.K % 128 != 0 || vectorMatmul()) {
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

void Encoder::matmulExperts(const Weight &w, BufView x, BufView y, BufView ids, uint32_t slots, uint32_t xStride,
                            uint32_t yStride, bool xPerSlot, uint32_t slotsPerX) {
  MatmulArgs a{};
  a.K = w.K;
  a.N = w.N;
  a.rowBytes = w.rowBytes;
  a.expertBytes = w.expertBytes;
  a.batch = 1;
  a.xStride = xStride;
  a.yStride = yStride;
  a.xPerSlot = xPerSlot;
  a.slotsPerX = slotsPerX;
  a.round = 1;
  a.experts = uint32_t(w.t->dims.at(2));
  const uint32_t L = std::min(32u, w.K / 32), G = 32 / L;
  const uint32_t perGroup = kRowsPerSimd * G * kSimdsPerGroup;
  [enc_ setComputePipelineState:gpu_.pipeline("matmul_experts_" + std::to_string(uint32_t(w.t->type)))];
  [enc_ setBuffer:w.view.buffer offset:w.view.offset atIndex:0];
  [enc_ setBuffer:x.buffer offset:x.offset atIndex:1];
  [enc_ setBuffer:y.buffer offset:y.offset atIndex:2];
  [enc_ setBytes:&a length:sizeof a atIndex:3];
  [enc_ setBuffer:ids.buffer offset:ids.offset atIndex:4];
  [enc_ dispatchThreadgroups:MTLSizeMake((w.N + perGroup - 1) / perGroup, slots, 1)
       threadsPerThreadgroup:MTLSizeMake(32 * kSimdsPerGroup, 1, 1)];
  profiled("matmul_experts " + weightName(w));
}

void Encoder::matmulGrouped(const Weight &w, BufView x, BufView y, BufView groups, uint32_t rows, uint32_t xStride,
                            uint32_t yStride, bool xPerSlot, uint32_t slotsPerX) {
  MatmulArgs a{};
  a.K = w.K;
  a.N = w.N;
  a.rowBytes = w.rowBytes;
  a.expertBytes = w.expertBytes;
  a.xStride = xStride;
  a.yStride = yStride;
  a.xPerSlot = xPerSlot;
  a.slotsPerX = slotsPerX;
  a.round = 1;
  // At most 8 routed experts a row have slots.
  const uint32_t experts = std::min(uint32_t(w.t->dims.at(2)), rows * 8);
  const uint32_t L = std::min(32u, w.K / 32), G = 32 / L;
  const uint32_t perGroup = kRowsPerSimd * G * kSimdsPerGroup;
  const bool hybrid = w.K >= 2048 && w.K % 256 == 0 && !vectorMatmul() && !vectorExperts() && fmaExperts() && isIqExpertType(w.t->type);
  const bool matrix = !hybrid && w.K % 128 == 0 && !vectorMatmul() && !vectorExperts();
  const char *prefix = hybrid ? "experts_hybrid_" : (matrix ? "mma_grouped_" : "matmul_grouped_");
  [enc_ setComputePipelineState:gpu_.pipeline(std::string(prefix) + std::to_string(uint32_t(w.t->type)))];
  [enc_ setBuffer:w.view.buffer offset:w.view.offset atIndex:0];
  [enc_ setBuffer:x.buffer offset:x.offset atIndex:1];
  [enc_ setBuffer:y.buffer offset:y.offset atIndex:2];
  [enc_ setBytes:&a length:sizeof a atIndex:3];
  [enc_ setBuffer:groups.buffer offset:groups.offset atIndex:4];
  const uint32_t rowsPerTg = 8u * kSimdsPerGroup;
  const uint32_t rowGroups = (hybrid || matrix) ? (w.N + rowsPerTg - 1) / rowsPerTg : (w.N + perGroup - 1) / perGroup;
  [enc_ dispatchThreadgroups:MTLSizeMake(rowGroups, experts, 1) threadsPerThreadgroup:MTLSizeMake(32 * kSimdsPerGroup, 1, 1)];
  profiled(std::string(hybrid ? "experts_hybrid " : (matrix ? "mma_grouped " : "matmul_grouped ")) + weightName(w));
}

void Encoder::fusedGateUpQ4(const ExpertQ4 &g, const ExpertQ4 &u, BufView x, BufView act, BufView groups, uint32_t rows,
                            uint32_t xStride, uint32_t yStride, uint32_t slotsPerX) {
  MatmulArgs a{};
  a.K = g.K;
  a.N = g.N;
  a.xStride = xStride;
  a.yStride = yStride;
  a.slotsPerX = slotsPerX;
  a.round = 1;
  const std::string kernel = "fused_gu_seq_16l_" + std::to_string(g.type) + "_" + std::to_string(u.type);
  const BufView gSc = g.sc.buffer ? g.sc : g.q4;
  const BufView uSc = u.sc.buffer ? u.sc : u.q4;
  [enc_ setComputePipelineState:gpu_.pipeline(kernel)];
  [enc_ setBuffer:g.q4.buffer offset:g.q4.offset atIndex:0];
  [enc_ setBuffer:gSc.buffer offset:gSc.offset atIndex:1];
  [enc_ setBuffer:g.d.buffer offset:g.d.offset atIndex:2];
  [enc_ setBuffer:u.q4.buffer offset:u.q4.offset atIndex:3];
  [enc_ setBuffer:uSc.buffer offset:uSc.offset atIndex:4];
  [enc_ setBuffer:u.d.buffer offset:u.d.offset atIndex:5];
  [enc_ setBuffer:x.buffer offset:x.offset atIndex:6];
  [enc_ setBuffer:act.buffer offset:act.offset atIndex:7];
  [enc_ setBytes:&a length:sizeof a atIndex:8];
  [enc_ setBuffer:groups.buffer offset:groups.offset atIndex:9];
  const uint32_t rowGroups = (g.N + 31) / 32;
  [enc_ dispatchThreadgroups:MTLSizeMake(rowGroups, rows * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  profiled("fused_gu_seq_16l");
}

void Encoder::downQ4(const ExpertQ4 &d, BufView x, BufView y, BufView groups, uint32_t rows, uint32_t xStride,
                     uint32_t yStride, bool xPerSlot, uint32_t slotsPerX) {
  MatmulArgs a{};
  a.K = d.K;
  a.N = d.N;
  a.xStride = xStride;
  a.yStride = yStride;
  a.xPerSlot = xPerSlot;
  a.slotsPerX = slotsPerX;
  a.round = 1;
  const std::string kernel = "down_q4_16l_" + std::to_string(d.type);
  const BufView dSc = d.sc.buffer ? d.sc : d.q4;
  [enc_ setComputePipelineState:gpu_.pipeline(kernel)];
  [enc_ setBuffer:d.q4.buffer offset:d.q4.offset atIndex:0];
  [enc_ setBuffer:dSc.buffer offset:dSc.offset atIndex:1];
  [enc_ setBuffer:d.d.buffer offset:d.d.offset atIndex:2];
  [enc_ setBuffer:x.buffer offset:x.offset atIndex:3];
  [enc_ setBuffer:y.buffer offset:y.offset atIndex:4];
  [enc_ setBytes:&a length:sizeof a atIndex:5];
  [enc_ setBuffer:groups.buffer offset:groups.offset atIndex:6];
  const uint32_t rowsPerTg = (d.type == 18 || d.type == 22) ? 64u : 32u;
  const uint32_t rowGroups = (d.N + rowsPerTg - 1u) / rowsPerTg;
  [enc_ dispatchThreadgroups:MTLSizeMake(rowGroups, rows * 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  profiled("down_q4_16l");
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
  for (id<MTLCommandBuffer> cb : buffers)
    if (cb.error) throw std::runtime_error(std::string("GPU command failed: ") + cb.error.localizedDescription.UTF8String);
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
  for (id<MTLCommandBuffer> cb : committed_)
    if (cb.error) throw std::runtime_error(std::string("GPU command failed: ") + cb.error.localizedDescription.UTF8String);
  return cb_.GPUEndTime - committed_.front().GPUStartTime;
}

} // namespace q4e
