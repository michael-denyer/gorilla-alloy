#pragma once

#include "gguf.hpp"

#include <cstdint>

namespace q4e {

float halfToFloat(uint16_t h);
float bf16ToFloat(uint16_t b);

// Dequantizes `count` elements (a whole number of blocks) starting at the
// block-aligned element `first` of a row-major tensor's bytes, as ggml's
// dequantize_row_* does.
void dequantize(GgmlType type, const uint8_t *data, uint64_t first, uint64_t count, float *out);

// Row r (of dims[0] elements) of a 2-D or 3-D tensor.
void dequantizeRow(const Tensor &t, uint64_t row, float *out);

} // namespace q4e
