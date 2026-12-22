#pragma once

namespace q4e {

class GgufModel;

// Throws unless `model` has the tensors of Qwen4-35B-A3B in the shapes that the kernels and the CPU
// reference are written for. Neither checks an index against a tensor's size.
void requireModelShapes(const GgufModel &model);

} // namespace q4e
