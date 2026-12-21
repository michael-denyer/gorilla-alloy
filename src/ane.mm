#include "ane.hpp"

#import <Foundation/Foundation.h>
#import <objc/runtime.h>

#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>

@protocol Q4eAneModel
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (NSDictionary *)modelAttributes;
@end
@protocol Q4eAneClient
+ (id)sharedConnection;
- (BOOL)compileModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)compiledModelExistsFor:(id)model;
- (void)purgeCompiledModel:(id)model;
- (BOOL)loadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)unloadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)evaluateWithModel:(id)model
                  options:(NSDictionary *)options
                  request:(id)request
                      qos:(unsigned)qos
                    error:(NSError **)error;
@end
@protocol Q4eAneSurface
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end
@protocol Q4eAneRequest
+ (id)requestWithInputs:(NSArray *)inputs
           inputIndices:(NSArray *)inputIndices
                outputs:(NSArray *)outputs
          outputIndices:(NSArray *)outputIndices
          weightsBuffer:(id)weights
              perfStats:(id)stats
         procedureIndex:(NSNumber *)procedure
           sharedEvents:(id)events
      transactionHandle:(id)handle;
@end

namespace q4e::ane {
namespace {

constexpr unsigned kQos = QOS_CLASS_USER_INITIATED;

struct Api {
  id<Q4eAneClient> client = nil;
  Class<Q4eAneModel> model = nil;
  Class<Q4eAneSurface> surface = nil;
  Class<Q4eAneRequest> request = nil;
  std::string error;
};

const Api &api() {
  static Api a = [] {
    Api r;
    if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) {
      r.error = std::string("AppleNeuralEngine does not load: ") + dlerror();
      return r;
    }
    Class client = NSClassFromString(@"_ANEClient");
    r.model = (Class<Q4eAneModel>)NSClassFromString(@"_ANEModel");
    r.surface = (Class<Q4eAneSurface>)NSClassFromString(@"_ANEIOSurfaceObject");
    r.request = (Class<Q4eAneRequest>)NSClassFromString(@"_ANERequest");
    if (!client || !r.model || !r.surface || !r.request) {
      r.error = "AppleNeuralEngine lacks a class this client uses";
      return r;
    }
    r.client = [(Class<Q4eAneClient>)client sharedConnection];
    if (!r.client) r.error = "AppleNeuralEngine gives no shared connection";
    return r;
  }();
  if (!a.error.empty()) throw std::runtime_error(a.error);
  return a;
}

[[noreturn]] void fail(const char *what, NSError *error) {
  throw std::runtime_error(std::string("ANE ") + what + " failed" +
                           (error ? std::string(": ") + error.description.UTF8String : std::string()));
}

uint64_t fnv1a(const void *data, size_t n, uint64_t h = 14695981039346656037ULL) {
  const auto *p = static_cast<const uint8_t *>(data);
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ULL;
  return h;
}

void writeFile(const std::filesystem::path &path, const void *data, size_t n) {
  std::ofstream out(path, std::ios::binary);
  out.write(static_cast<const char *>(data), std::streamsize(n));
  if (!out) throw std::runtime_error("cannot write " + path.string());
}

} // namespace

std::string unavailable() {
  try {
    (void)api();
  } catch (const std::exception &e) {
    return e.what();
  }
  return {};
}

std::string Surface::bufferType() const {
  const uint64_t stride = strideBytes / 2, plane = uint64_t(rows) * stride;
  return "tensor_buffer<fp16, shape=[1, 1, " + std::to_string(rows) + ", " + std::to_string(width) + "], strides=[" +
         std::to_string(plane) + ", " + std::to_string(plane) + ", " + std::to_string(stride) +
         ", 1], interleave_factors=[1, 1, 1, 1]>";
}

Surface makeSurface(uint32_t rows, uint32_t width) {
  Surface s;
  s.rows = rows;
  s.width = width;
  s.strideBytes = (width * 2 + 63) / 64 * 64;
  const uint64_t size = (uint64_t(s.strideBytes) * rows + 16383) / 16384 * 16384;
  NSDictionary *props = @{
    (id)kIOSurfaceWidth : @(width),
    (id)kIOSurfaceHeight : @(rows),
    (id)kIOSurfaceBytesPerElement : @2,
    (id)kIOSurfaceBytesPerRow : @(s.strideBytes),
    (id)kIOSurfaceAllocSize : @(size),
    (id)kIOSurfacePixelFormat : @(0x4c303068), // 'L00h'
  };
  s.surface = IOSurfaceCreate((__bridge CFDictionaryRef)props);
  if (!s.surface) throw std::runtime_error("IOSurface creation failed");
  if (IOSurfaceGetBytesPerRow(s.surface) != s.strideBytes) throw std::runtime_error("IOSurface took another stride");
  return s;
}

void freeSurface(Surface &s) {
  if (s.surface) CFRelease(s.surface);
  s.surface = nullptr;
}

WeightBlob::WeightBlob() : bytes_(64, 0) {}

uint64_t WeightBlob::add(const uint16_t *values, uint64_t count) {
  const uint64_t meta = (bytes_.size() + 63) / 64 * 64;
  const uint64_t data = meta + 64;
  const uint64_t size = count * 2;
  bytes_.resize(data + size, 0);
  auto put = [&](uint64_t at, auto v) { std::memcpy(bytes_.data() + at, &v, sizeof v); };
  put(meta, uint32_t{0xdeadbeef});
  put(meta + 4, uint32_t{1}); // fp16
  put(meta + 8, size);
  put(meta + 16, data);
  std::memcpy(bytes_.data() + data, values, size);
  ++count_;
  return meta;
}

const std::vector<uint8_t> &WeightBlob::bytes() {
  std::memcpy(bytes_.data(), &count_, 4);
  const uint32_t version = 2;
  std::memcpy(bytes_.data() + 4, &version, 4);
  bytes_.resize((bytes_.size() + 63) / 64 * 64, 0);
  return bytes_;
}

struct Program::Impl {
  id model = nil;
  struct Proc {
    uint32_t index;
    std::vector<uint32_t> inputs;
    uint32_t output;
  };
  std::map<std::string, Proc> procs;
  bool loaded = false;
};

Program::Program(const std::string &mil, const std::vector<uint8_t> &weights) : impl_(new Impl) {
  const Api &a = api();
  char key[17];
  std::snprintf(key, sizeof key, "%016llx",
                (unsigned long long)fnv1a(weights.data(), weights.size(), fnv1a(mil.data(), mil.size())));
  const std::filesystem::path dir =
      std::filesystem::path(getenv("HOME")) / "Library/Caches/q4e-ane" / key;
  std::filesystem::create_directories(dir);
  writeFile(dir / "model.mil", mil.data(), mil.size());
  writeFile(dir / "weights.bin", weights.data(), weights.size());
  @autoreleasepool {
    impl_->model = [a.model modelAtURL:[NSURL fileURLWithPath:@(dir.c_str()) isDirectory:YES] key:@(key)];
    if (!impl_->model) fail("model creation", nil);
    NSError *err = nil;
    if (![a.client compiledModelExistsFor:impl_->model]) {
      NSDictionary *opts = @{@"kANEFModelType" : @"kANEFModelMIL", @"kANEFNetPlistFilenameKey" : @"model.mil"};
      if (![a.client compileModel:impl_->model options:opts qos:kQos error:&err]) fail("compilation", err);
    }
    if (![a.client loadModel:impl_->model options:@{} qos:kQos error:&err]) fail("load", err);
    impl_->loaded = true;
    NSDictionary *desc = [impl_->model modelAttributes][@"ANEFModelDescription"];
    NSDictionary *names = desc[@"kANEFModelProcedureNameToIDMapKey"];
    NSArray *entries = desc[@"ANEFModelProcedures"];
    if (![names isKindOfClass:NSDictionary.class] || ![entries isKindOfClass:NSArray.class])
      throw std::runtime_error("ANE program does not describe its procedures");
    std::map<uint32_t, Impl::Proc> byIndex;
    for (NSDictionary *e in entries) {
      Impl::Proc p;
      p.index = [e[@"ANEFModelProcedureID"] unsignedIntValue];
      for (NSNumber *n in e[@"ANEFModelInputSymbolIndexArray"]) p.inputs.push_back(n.unsignedIntValue);
      p.output = [e[@"ANEFModelOutputSymbolIndexArray"][0] unsignedIntValue];
      byIndex[p.index] = p;
    }
    for (NSString *name in names) impl_->procs[name.UTF8String] = byIndex.at([names[name] unsignedIntValue]);
  }
}

Program::~Program() {
  if (!impl_->loaded) return;
  @autoreleasepool {
    NSError *err = nil;
    [api().client unloadModel:impl_->model options:@{} qos:kQos error:&err];
  }
}

void Program::evaluate(const std::string &function, const std::vector<const Surface *> &inputs,
                       const Surface &output) {
  const Api &a = api();
  auto it = impl_->procs.find(function);
  if (it == impl_->procs.end()) throw std::runtime_error("ANE program has no function " + function);
  const Impl::Proc &p = it->second;
  if (inputs.size() != p.inputs.size()) throw std::runtime_error("ANE input count mismatch for " + function);
  @autoreleasepool {
    NSMutableArray *ins = [NSMutableArray array], *inIdx = [NSMutableArray array];
    for (size_t i = 0; i < inputs.size(); ++i) {
      [ins addObject:[a.surface objectWithIOSurface:inputs[i]->surface]];
      [inIdx addObject:@(p.inputs[i])];
    }
    id out = [a.surface objectWithIOSurface:output.surface];
    id request = [a.request requestWithInputs:ins
                                 inputIndices:inIdx
                                      outputs:@[ out ]
                                outputIndices:@[ @(p.output) ]
                                weightsBuffer:nil
                                    perfStats:nil
                               procedureIndex:@(p.index)
                                 sharedEvents:nil
                            transactionHandle:nil];
    NSError *err = nil;
    if (![a.client evaluateWithModel:impl_->model options:@{} request:request qos:kQos error:&err])
      fail("evaluation", err);
  }
}

} // namespace q4e::ane
