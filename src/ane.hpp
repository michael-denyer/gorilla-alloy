#pragma once

// A minimal client of the Neural Engine through the private AppleNeuralEngine
// framework (the approach splash's runtime/ane/Program.mm takes): a MIL
// program text and its constant weights compile and load once, and each
// evaluation reads and writes IOSurfaces that Metal can wrap without a copy.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#import <IOSurface/IOSurface.h>

namespace q4e::ane {

// An IOSurface of `rows` rows of `width` fp16 values, each row padded to 64 bytes.
struct Surface {
  IOSurfaceRef surface = nullptr;
  uint32_t rows = 0, width = 0, strideBytes = 0;
  uint16_t *data() const { return static_cast<uint16_t *>(IOSurfaceGetBaseAddress(surface)); }
  uint64_t bytes() const { return uint64_t(strideBytes) * rows; }
  // MIL strides and buffer type of the surface, as a program reads or writes it.
  std::string bufferType() const;
};
Surface makeSurface(uint32_t rows, uint32_t width);
void freeSurface(Surface &s);

// fp16 constants for a program's weights.bin, in MIL blob storage format:
// add() returns the offset a BLOBFILE names.
class WeightBlob {
public:
  WeightBlob();
  uint64_t add(const uint16_t *values, uint64_t count);
  const std::vector<uint8_t> &bytes();

private:
  std::vector<uint8_t> bytes_;
  uint32_t count_ = 0;
};

class Program {
public:
  // Compiles (or reuses the service's cached compilation) and loads.
  Program(const std::string &mil, const std::vector<uint8_t> &weights);
  ~Program();
  Program(const Program &) = delete;
  Program &operator=(const Program &) = delete;

  // Synchronous evaluation of `function` over input surfaces (in MIL parameter order) into one output.
  void evaluate(const std::string &function, const std::vector<const Surface *> &inputs, const Surface &output);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Why the framework cannot be used here, or empty.
std::string unavailable();

} // namespace q4e::ane
