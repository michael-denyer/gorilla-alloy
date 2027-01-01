#include "ane.hpp"

#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <objc/runtime.h>

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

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
  const char *msg = error ? error.description.UTF8String : nullptr;
  throw std::runtime_error(std::string("ANE ") + what + " failed" +
                           (msg ? std::string(": ") + msg : std::string()));
}

std::string sha256Hex32(const std::string &mil, const std::vector<uint8_t> &weights) {
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  auto feed = [&](const void *data, size_t n) {
    const uint64_t len = uint64_t(n);
    CC_SHA256_Update(&ctx, &len, sizeof len);
    const auto *p = static_cast<const uint8_t *>(data);
    size_t off = 0;
    while (off < n) {
      const size_t chunk = std::min<size_t>(n - off, 1u << 30);
      CC_SHA256_Update(&ctx, p + off, CC_LONG(chunk));
      off += chunk;
    }
  };
  feed(mil.data(), mil.size());
  feed(weights.data(), weights.size());
  uint8_t digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(digest, &ctx);
  char hex[33];
  for (int i = 0; i < 16; ++i) std::snprintf(hex + i * 2, 3, "%02x", digest[i]);
  hex[32] = '\0';
  return hex;
}

void writeFile(const std::filesystem::path &path, const void *data, size_t n) {
  std::string tmpl = path.string() + ".tmp.XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  const int fd = ::mkstemp(buf.data());
  if (fd < 0) throw std::runtime_error("cannot create temp file for " + path.string());
  ::fchmod(fd, 0600);
  const auto *p = static_cast<const uint8_t *>(data);
  size_t off = 0;
  while (off < n) {
    const ssize_t w = ::write(fd, p + off, n - off);
    if (w > 0) {
      off += size_t(w);
      continue;
    }
    if (w < 0 && errno == EINTR) continue;
    ::close(fd);
    ::unlink(buf.data());
    throw std::runtime_error("cannot write " + path.string());
  }
  if (::close(fd) != 0 || ::rename(buf.data(), path.c_str()) != 0) {
    ::unlink(buf.data());
    throw std::runtime_error("cannot commit " + path.string());
  }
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
  const uint64_t stride = (uint64_t(width) * 2 + 63) / 64 * 64;
  if (stride > UINT32_MAX) throw std::runtime_error("IOSurface stride overflow");
  s.strideBytes = uint32_t(stride);
  const uint64_t size = (stride * rows + 16383) / 16384 * 16384;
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
  if (IOSurfaceGetBytesPerRow(s.surface) != s.strideBytes) {
    CFRelease(s.surface);
    s.surface = nullptr;
    throw std::runtime_error("IOSurface took another stride");
  }
  return s;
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
  try {
    const Api &a = api();
    const char *home = ::getenv("HOME");
    if (!home || !*home) throw std::runtime_error("HOME environment variable is unset");
    const std::string key = sha256Hex32(mil, weights);
    const std::filesystem::path dir = std::filesystem::path(home) / "Library/Caches/q4e-ane" / key;
    std::filesystem::create_directories(dir);
    ::chmod(dir.c_str(), 0700);
    auto needsWrite = [](const std::filesystem::path &p, size_t expected) {
      std::error_code ec;
      return !std::filesystem::exists(p, ec) || ec || std::filesystem::file_size(p, ec) != expected || ec;
    };
    if (needsWrite(dir / "model.mil", mil.size())) writeFile(dir / "model.mil", mil.data(), mil.size());
    if (needsWrite(dir / "weights.bin", weights.size())) writeFile(dir / "weights.bin", weights.data(), weights.size());
    @autoreleasepool {
      impl_->model = [a.model modelAtURL:[NSURL fileURLWithPath:@(dir.c_str()) isDirectory:YES] key:@(key.c_str())];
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
      for (id entry in entries) {
        if (![entry isKindOfClass:NSDictionary.class]) throw std::runtime_error("ANE procedure entry is not a dict");
        NSDictionary *e = entry;
        NSArray *outs = e[@"ANEFModelOutputSymbolIndexArray"];
        NSArray *ins = e[@"ANEFModelInputSymbolIndexArray"];
        NSNumber *procId = e[@"ANEFModelProcedureID"];
        if (![outs isKindOfClass:NSArray.class] || outs.count == 0 || ![outs[0] isKindOfClass:NSNumber.class] ||
            ![procId isKindOfClass:NSNumber.class] || (ins && ![ins isKindOfClass:NSArray.class]))
          throw std::runtime_error("ANE procedure missing valid metadata");
        Impl::Proc p;
        p.index = procId.unsignedIntValue;
        for (id n in ins) {
          if (![n isKindOfClass:NSNumber.class]) throw std::runtime_error("ANE input symbol index is not a number");
          p.inputs.push_back([n unsignedIntValue]);
        }
        p.output = [outs[0] unsignedIntValue];
        byIndex[p.index] = p;
      }
      for (id rawName in names) {
        if (![rawName isKindOfClass:NSString.class]) throw std::runtime_error("ANE procedure name is not a string");
        NSString *name = rawName;
        id rawId = names[name];
        if (![rawId isKindOfClass:NSNumber.class]) throw std::runtime_error("ANE procedure ID is not a number");
        if (!name.UTF8String) throw std::runtime_error("ANE procedure name is invalid UTF-8");
        const auto it = byIndex.find([rawId unsignedIntValue]);
        if (it == byIndex.end()) throw std::runtime_error("ANE procedure ID missing from metadata");
        impl_->procs[name.UTF8String] = it->second;
      }
    }
  } catch (...) {
    if (impl_ && impl_->loaded) {
      @autoreleasepool {
        NSError *err = nil;
        [api().client unloadModel:impl_->model options:@{} qos:kQos error:&err];
      }
      impl_->loaded = false;
    }
    impl_.reset();
    throw;
  }
}

Program::~Program() {
  if (!impl_ || !impl_->loaded) return;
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
