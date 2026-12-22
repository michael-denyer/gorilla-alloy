// Compares q4e::dequantize with libggml-base's dequantize_row_* on rows of one tensor per type in the GGUF.
#include "../src/dequant.hpp"
#include <bit>
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <map>
#include <vector>
int main(int argc, char **argv) {
  void *ggml = dlopen(argc > 2 ? argv[2] : "/opt/homebrew/lib/libggml-base.dylib", RTLD_NOW);
  if (!ggml) { std::printf("dlopen: %s\n", dlerror()); return 2; }
  const std::map<q4e::GgmlType, const char *> sym = {
      {q4e::GgmlType::Q8_0, "dequantize_row_q8_0"},     {q4e::GgmlType::Q4_K, "dequantize_row_q4_K"},
      {q4e::GgmlType::Q5_K, "dequantize_row_q5_K"},     {q4e::GgmlType::Q6_K, "dequantize_row_q6_K"},
      {q4e::GgmlType::IQ2_XS, "dequantize_row_iq2_xs"}, {q4e::GgmlType::IQ3_XXS, "dequantize_row_iq3_xxs"},
      {q4e::GgmlType::IQ4_NL, "dequantize_row_iq4_nl"}, {q4e::GgmlType::IQ3_S, "dequantize_row_iq3_s"},
      {q4e::GgmlType::IQ2_S, "dequantize_row_iq2_s"},   {q4e::GgmlType::IQ4_XS, "dequantize_row_iq4_xs"},
      {q4e::GgmlType::BF16, "ggml_bf16_to_fp32_row"}};
  q4e::GgufModel model(argv[1]);
  std::map<q4e::GgmlType, const q4e::Tensor *> pick;
  for (auto &[n, t] : model.tensors) if (!pick.count(t.type) && t.dims.size() >= 2) pick[t.type] = &t;
  int bad = 0;
  for (auto &[type, t] : pick) {
    auto it = sym.find(type);
    if (it == sym.end()) { std::printf("%-8s %s: no ggml symbol, skipped\n", q4e::typeName(type), t->name.c_str()); continue; }
    using Fn = void (*)(const void *, float *, int64_t);
    auto fn = reinterpret_cast<Fn>(dlsym(ggml, it->second));
    const uint64_t rows = t->elements() / t->dims[0];
    uint64_t mismatches = 0, checked = 0;
    std::vector<float> a(t->dims[0]), b(t->dims[0]);
    for (uint64_t r : {uint64_t(0), uint64_t(1), rows / 3, rows / 2, rows - 1}) {
      q4e::dequantizeRow(*t, r, a.data());
      fn(t->data + r * t->rowBytes(), b.data(), int64_t(t->dims[0]));
      for (size_t k = 0; k < a.size(); ++k) mismatches += std::bit_cast<uint32_t>(a[k]) != std::bit_cast<uint32_t>(b[k]);
      checked += a.size();
    }
    std::printf("%-8s %-40s %llu values, %llu bitwise mismatches\n", q4e::typeName(type), t->name.c_str(),
                (unsigned long long)checked, (unsigned long long)mismatches);
    bad += mismatches != 0;
  }
  return bad;
}
