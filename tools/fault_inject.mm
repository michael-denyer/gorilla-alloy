// Makes a program meet failures that a test cannot cause from outside. Load it with
// DYLD_INSERT_LIBRARIES: while the file named by $FAULT_GPU exists every GPU command reports an
// error, and while the one named by $FAULT_THREADS exists no thread can be made.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cerrno>
#include <cstdlib>
#include <objc/runtime.h>
#include <pthread.h>
#include <unistd.h>

namespace {

bool active(const char *variable) {
  const char *path = std::getenv(variable);
  return path && ::access(path, F_OK) == 0;
}

int createThread(pthread_t *thread, const pthread_attr_t *attr, void *(*start)(void *), void *arg) {
  return active("FAULT_THREADS") ? EAGAIN : ::pthread_create(thread, attr, start, arg);
}

struct Interpose {
  int (*replacement)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
  int (*original)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
};
__attribute__((used, section("__DATA,__interpose"))) const Interpose kThreads = {createThread, ::pthread_create};

__attribute__((constructor)) void install() {
  id<MTLCommandBuffer> sample = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
  const Method method = class_getInstanceMethod(object_getClass(sample), @selector(error));
  const auto original = reinterpret_cast<NSError *(*)(id, SEL)>(method_getImplementation(method));
  method_setImplementation(method, imp_implementationWithBlock(^NSError *(id self) {
    if (!active("FAULT_GPU")) return original(self, @selector(error));
    return [NSError errorWithDomain:@"fault_inject"
                               code:1
                           userInfo:@{NSLocalizedDescriptionKey : @"injected failure"}];
  }));
}

} // namespace
