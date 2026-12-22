// Makes a program meet failures that a test cannot cause from outside. Load it with
// DYLD_INSERT_LIBRARIES. While the file named by $FAULT_THREADS exists, no thread can be made.
// While the one named by $FAULT_GPU exists, each GPU command reports an error and its work is not
// done. A number N in that file makes only the Nth command from then on fail; the file counts down.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <objc/runtime.h>
#include <pthread.h>
#include <unistd.h>

namespace {

int createThread(pthread_t *thread, const pthread_attr_t *attr, void *(*start)(void *), void *arg) {
  const char *path = std::getenv("FAULT_THREADS");
  return path && ::access(path, F_OK) == 0 ? EAGAIN : ::pthread_create(thread, attr, start, arg);
}

struct Interpose {
  int (*replacement)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
  int (*original)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
};
__attribute__((used, section("__DATA,__interpose"))) const Interpose kThreads = {createThread, ::pthread_create};

bool nextCommandFails() {
  const char *path = std::getenv("FAULT_GPU");
  if (!path) return false;
  std::ifstream file(path);
  if (!file) return false;
  int left = 0;
  if (!(file >> left)) return true;
  if (left > 0) std::ofstream(path) << left - 1;
  return left == 1;
}

const char kStandIn = 0; // its address is the key for the empty command buffer that runs in place of a failed one

__attribute__((constructor)) void install() {
  const Class type = object_getClass([[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer]);
  const Method commit = class_getInstanceMethod(type, @selector(commit));
  const Method wait = class_getInstanceMethod(type, @selector(waitUntilCompleted));
  const Method error = class_getInstanceMethod(type, @selector(error));
  const auto realCommit = reinterpret_cast<void (*)(id, SEL)>(method_getImplementation(commit));
  const auto realWait = reinterpret_cast<void (*)(id, SEL)>(method_getImplementation(wait));
  const auto realError = reinterpret_cast<NSError *(*)(id, SEL)>(method_getImplementation(error));
  method_setImplementation(commit, imp_implementationWithBlock(^(id<MTLCommandBuffer> self) {
    id<MTLCommandBuffer> commands = self;
    if (nextCommandFails()) {
      commands = [self.commandQueue commandBuffer];
      objc_setAssociatedObject(self, &kStandIn, commands, OBJC_ASSOCIATION_RETAIN);
    }
    realCommit(commands, @selector(commit));
  }));
  method_setImplementation(wait, imp_implementationWithBlock(^(id self) {
    realWait(objc_getAssociatedObject(self, &kStandIn) ?: self, @selector(waitUntilCompleted));
  }));
  method_setImplementation(error, imp_implementationWithBlock(^NSError *(id self) {
    if (!objc_getAssociatedObject(self, &kStandIn)) return realError(self, @selector(error));
    return [NSError errorWithDomain:@"fault_inject"
                               code:1
                           userInfo:@{NSLocalizedDescriptionKey : @"injected failure"}];
  }));
}

} // namespace
