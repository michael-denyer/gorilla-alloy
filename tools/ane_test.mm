// Neural Engine smoke test: Y[R][N] = X[R][K] W[K][N], W an fp16 constant, against the CPU.
#include "../src/ane.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace q4e;
static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }
int main(int argc, char **argv) {
  const uint32_t R = argc > 1 ? atoi(argv[1]) : 8, K = argc > 2 ? atoi(argv[2]) : 2048, N = argc > 3 ? atoi(argv[3]) : 6144;
  if (auto why = ane::unavailable(); !why.empty()) { std::printf("unavailable: %s\n", why.c_str()); return 2; }
  std::mt19937 rng(3);
  std::normal_distribution<float> nd(0.f, 0.02f);
  std::vector<uint16_t> w(size_t(K) * N);
  for (auto &v : w) v = f2h(nd(rng));
  ane::WeightBlob blob;
  const uint64_t off = blob.add(w.data(), w.size());
  ane::Surface x = ane::makeSurface(R, K), y = ane::makeSurface(R, N);
  std::string R_ = std::to_string(R), K_ = std::to_string(K), N_ = std::to_string(N);
  std::string mil = "program(1.3)\n{\n    func mm<ios18>(" + x.bufferType() + " x) {\n" +
      "        tensor<fp16, [1, 1, " + R_ + ", " + K_ + "]> xt = tensor_buffer_to_tensor<ios17>(input = x);\n" +
      "        tensor<fp16, [1, 1, " + K_ + ", " + N_ + "]> w = const()[name = string(\"w\"), val = tensor<fp16, [1, 1, " + K_ + ", " + N_ +
      "]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" + std::to_string(off) + ")))];\n" +
      "        tensor<fp16, [1, 1, " + R_ + ", " + N_ + "]> yt = matmul(transpose_x = bool(false), transpose_y = bool(false), x = xt, y = w);\n" +
      "        " + y.bufferType() + " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([" +
      std::to_string(uint64_t(R) * y.strideBytes / 2) + ", " + std::to_string(uint64_t(R) * y.strideBytes / 2) + ", " + std::to_string(y.strideBytes / 2) + ", 1]));\n" +
      "    } -> (y);\n}\n";
  auto t0 = std::chrono::steady_clock::now();
  ane::Program prog(mil, blob.bytes());
  auto t1 = std::chrono::steady_clock::now();
  std::vector<float> xs(size_t(R) * K);
  for (uint32_t r = 0; r < R; ++r)
    for (uint32_t k = 0; k < K; ++k) { xs[r * K + k] = h2f(f2h(nd(rng) * 50)); x.data()[r * x.strideBytes / 2 + k] = f2h(xs[r * K + k]); }
  std::vector<double> ms;
  const int iterations = argc > 4 ? atoi(argv[4]) : 20;
  for (int i = 0; i < iterations; ++i) {
    auto a = std::chrono::steady_clock::now();
    prog.evaluate("mm", {&x}, y);
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
  }
  std::sort(ms.begin(), ms.end());
  double maxRel = 0;
  for (uint32_t r = 0; r < R; ++r)
    for (uint32_t n = 0; n < N; n += 7) {
      double s = 0, mag = 0;
      for (uint32_t k = 0; k < K; ++k) s += xs[r * K + k] * h2f(w[size_t(k) * N + n]), mag += std::fabs(xs[r * K + k] * h2f(w[size_t(k) * N + n]));
      maxRel = std::max(maxRel, std::fabs(h2f(y.data()[r * y.strideBytes / 2 + n]) - s) / mag);
    }
  const double gb = double(K) * N * 2 / 1e9;
  std::printf("R=%u K=%u N=%u: compile+load %.0f ms; eval median %.3f ms (min %.3f, p90 %.3f, max %.3f) over %d = %.1f GB/s of weights; max |err|/sum|terms| %.2e\n",
              R, K, N, std::chrono::duration<double, std::milli>(t1 - t0).count(), ms[ms.size() / 2], ms.front(),
              ms[ms.size() * 9 / 10], ms.back(), iterations, gb / (ms[ms.size() / 2] / 1e3), maxRel);
}
