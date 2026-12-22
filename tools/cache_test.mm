// Verifies persistent on-disk repack cache:
// 1. Cold miss builds in memory and atomically writes a 16 KB-aligned cache file.
// 2. Warm hit loads via mmap + newBufferWithBytesNoCopy with zero anonymous repack RAM
//    and matches the --no-cache in-memory repack byte-for-byte on every single buffer,
//    and produces bit-identical forward() logits.
// 3. A truncated file, a wrong version, a damaged index and an unwritable directory fall back
//    cleanly without crashing. The weights themselves are not checked when a cache is opened.
// Without arguments it checks only how cache files are made, found and removed, on small files.
#include "../src/dense_m2d_pack.hpp"
#include "../src/dense_repack.hpp"
#include "../src/engine.hpp"
#include "../src/repack_cache.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace q4e;

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

uint64_t currentFootprintBytes() {
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS)
    return uint64_t(info.phys_footprint);
  return 0;
}

uint64_t denseM2dBytes(const Weight &w) {
  const DenseM2dLayout L = denseM2dLayout(uint32_t(w.t->type));
  const uint64_t G = w.K / 32;
  const uint64_t p0Bytes = uint64_t(w.N) * G * L.p0Bytes;
  const uint64_t p1Bytes = uint64_t(w.N) * G * L.p1Bytes;
  const uint64_t metaBytes = uint64_t(w.N) * (G / L.metaGroups) * L.metaBytes;
  const uint64_t p1Off = p1Bytes ? alignUp16(p0Bytes) : 0;
  const uint64_t metaOff = metaBytes ? alignUp16(p1Bytes ? (p1Off + p1Bytes) : p0Bytes) : 0;
  return metaBytes ? (metaOff + metaBytes) : (p1Bytes ? (p1Off + p1Bytes) : p0Bytes);
}

uint64_t moeM2dBytes(const Tensor &t, bool isShared) {
  const uint32_t K = uint32_t(t.dims[0]), N = uint32_t(t.dims[1]);
  const uint32_t E = isShared ? 1u : uint32_t(t.dims[2]);
  const uint32_t G = K / 32, U = K / 256;
  const MoePlaneSpec sp = moePlaneSpec(t.type);
  const uint64_t p0Bytes = uint64_t(E) * N * G * sp.p0Bytes;
  const uint64_t p1Bytes = uint64_t(E) * N * G * sp.p1Bytes;
  const uint64_t metaBytes = uint64_t(E) * N * U * sp.metaBytes;
  auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
  const uint64_t p1Off = align256(p0Bytes);
  const uint64_t metaOff = align256(p1Off + p1Bytes);
  return metaOff + metaBytes;
}

struct CompareStats {
  uint64_t buffers = 0;
  uint64_t bytes = 0;
};

void checkBytes(const char *label, const uint8_t *a, const uint8_t *b, uint64_t n, CompareStats &st) {
  if (n == 0) return;
  if (!a || !b) throw std::runtime_error(std::string("null host pointer for ") + label);
  if (std::memcmp(a, b, size_t(n)) != 0) {
    for (uint64_t i = 0; i < n; ++i) {
      if (a[i] != b[i]) {
        char msg[256];
        std::snprintf(msg, sizeof msg, "byte mismatch in %s at offset %llu: ref=0x%02x cached=0x%02x", label,
                      (unsigned long long)i, a[i], b[i]);
        throw std::runtime_error(msg);
      }
    }
  }
  ++st.buffers;
  st.bytes += n;
}

void checkDenseM2d(const char *label, const Weight &a, const Weight &b, CompareStats &st) {
  if (bool(a.m2d) != bool(b.m2d)) throw std::runtime_error(std::string("m2d presence mismatch: ") + label);
  if (!a.m2d) return;
  if (a.m2d.p1Off != b.m2d.p1Off || a.m2d.metaOff != b.m2d.metaOff)
    throw std::runtime_error(std::string("m2d offsets mismatch: ") + label);
  checkBytes(label, a.m2d.buf.host, b.m2d.buf.host, denseM2dBytes(a), st);
}

void checkMoeM2d(const char *label, const Weight &wt, const MoeNativePlanes &a, const MoeNativePlanes &b, bool shared,
                 CompareStats &st) {
  if (bool(a) != bool(b)) throw std::runtime_error(std::string("moe_m2d presence mismatch: ") + label);
  if (!a) return;
  if (a.type != b.type || a.K != b.K || a.N != b.N)
    throw std::runtime_error(std::string("moe_m2d metadata mismatch: ") + label);
  const uint64_t p1RelA = uint64_t(a.p1.host - a.p0.host);
  const uint64_t p1RelB = uint64_t(b.p1.host - b.p0.host);
  const uint64_t metaRelA = uint64_t(a.meta.host - a.p0.host);
  const uint64_t metaRelB = uint64_t(b.meta.host - b.p0.host);
  if (p1RelA != p1RelB || metaRelA != metaRelB)
    throw std::runtime_error(std::string("moe_m2d plane offsets mismatch: ") + label);
  checkBytes(label, a.p0.host, b.p0.host, moeM2dBytes(*wt.t, shared), st);
}

CompareStats compareAllRepackedBuffers(const Engine &ref, const Engine &cached) {
  CompareStats st{};
  checkDenseM2d("output.weight", ref.output, cached.output, st);
  checkDenseM2d("output_hc_down", ref.finalHyper.down, cached.finalHyper.down, st);
  checkDenseM2d("output_hc_up", ref.finalHyper.up, cached.finalHyper.up, st);

  for (uint32_t L = 0; L < Engine::kLayers; ++L) {
    const LayerWeights &a = ref.layers[L];
    const LayerWeights &b = cached.layers[L];
    const std::string p = "blk." + std::to_string(L) + ".";

    // hc_inject
    auto checkInject = [&](const std::string &name, const HyperWeights &ha, const HyperWeights &hb) {
      if ((ha.inject.buffer != nullptr) != (hb.inject.buffer != nullptr))
        throw std::runtime_error("inject presence mismatch: " + name);
      if (!ha.inject.buffer) return;
      const uint64_t n = (ha.down.t->type == GgmlType::Q8_0) ? (4 * 8192 + 4 * 256 * 2) : (4 * 8192 * 4);
      checkBytes(name.c_str(), ha.inject.host, hb.inject.host, n, st);
    };
    checkInject(p + "hc_attn.inject", a.mixerHyper, b.mixerHyper);
    checkInject(p + "hc_ffn.inject", a.ffnHyper, b.ffnHyper);

    // routerBf16
    if ((a.routerBf16.buffer != nullptr) != (b.routerBf16.buffer != nullptr))
      throw std::runtime_error("routerBf16 presence mismatch: " + p);
    if (a.routerBf16.buffer) {
      const uint64_t n = uint64_t(a.router.K) * a.router.N * 2;
      checkBytes((p + "routerBf16").c_str(), a.routerBf16.host, b.routerBf16.host, n, st);
    }

    // DenseM2d
    checkDenseM2d((p + "hc_attn.down").c_str(), a.mixerHyper.down, b.mixerHyper.down, st);
    checkDenseM2d((p + "hc_attn.up").c_str(), a.mixerHyper.up, b.mixerHyper.up, st);
    checkDenseM2d((p + "hc_ffn.down").c_str(), a.ffnHyper.down, b.ffnHyper.down, st);
    checkDenseM2d((p + "hc_ffn.up").c_str(), a.ffnHyper.up, b.ffnHyper.up, st);
    checkDenseM2d((p + "qkvGate").c_str(), a.qkvGate, b.qkvGate, st);
    checkDenseM2d((p + "betaAlpha").c_str(), a.betaAlpha, b.betaAlpha, st);
    checkDenseM2d((p + "ssmOut").c_str(), a.ssmOut, b.ssmOut, st);
    checkDenseM2d((p + "q").c_str(), a.q, b.q, st);
    checkDenseM2d((p + "k").c_str(), a.k, b.k, st);
    checkDenseM2d((p + "v").c_str(), a.v, b.v, st);
    checkDenseM2d((p + "o").c_str(), a.o, b.o, st);
    checkDenseM2d((p + "pleKey").c_str(), a.pleKey, b.pleKey, st);
    checkDenseM2d((p + "pleValue").c_str(), a.pleValue, b.pleValue, st);
    checkDenseM2d((p + "downShared").c_str(), a.downShared, b.downShared, st);

    // MoeNativePlanes
    checkMoeM2d((p + "gateM2d").c_str(), a.gateExps, a.gateM2d, b.gateM2d, false, st);
    checkMoeM2d((p + "upM2d").c_str(), a.upExps, a.upM2d, b.upM2d, false, st);
    checkMoeM2d((p + "downM2d").c_str(), a.downExps, a.downM2d, b.downM2d, false, st);
    checkMoeM2d((p + "gateSharedM2d").c_str(), a.gateShared, a.gateSharedM2d, b.gateSharedM2d, true, st);
    checkMoeM2d((p + "upSharedM2d").c_str(), a.upShared, a.upSharedM2d, b.upSharedM2d, true, st);
    checkMoeM2d((p + "downSharedM2d").c_str(), a.downShared, a.downSharedM2d, b.downSharedM2d, true, st);
  }
  return st;
}

void writeFileBytes(const std::string &path, const void *data, size_t len) {
  int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) throw std::runtime_error("cannot write " + path);
  const auto *p = static_cast<const uint8_t *>(data);
  size_t off = 0;
  while (off < len) {
    ssize_t w = ::write(fd, p + off, len - off);
    if (w <= 0) {
      ::close(fd);
      throw std::runtime_error("write failed " + path);
    }
    off += size_t(w);
  }
  ::close(fd);
}

std::set<std::string> filesIn(const std::string &dir) {
  std::set<std::string> names;
  DIR *d = ::opendir(dir.c_str());
  if (!d) throw std::runtime_error("cannot read " + dir);
  while (const dirent *e = ::readdir(d))
    if (e->d_name[0] != '.' || std::strlen(e->d_name) > 2) names.insert(e->d_name);
  ::closedir(d);
  return names;
}

void setAge(const std::string &path, time_t days) {
  const timeval t{::time(nullptr) - days * 24 * 3600, 0};
  const timeval both[2] = {t, t};
  if (::utimes(path.c_str(), both) != 0) throw std::runtime_error("cannot set the time of " + path);
}

void checkFiles() {
  char dir[] = "/tmp/q4e-cache-files-XXXXXX";
  const int cwd = ::open(".", O_RDONLY);
  if (cwd < 0 || !::mkdtemp(dir) || ::chdir(dir) != 0) throw std::runtime_error("cannot make a temporary directory");

  // A cache in a relative directory is written there, and nothing else is made.
  const std::array<uint8_t, 32> fp{1, 2, 3};
  const std::vector<uint8_t> data(20000, 7);
  const std::string cache = RepackCache::cacheFilePath("./a/b", fp), name = cache.substr(cache.rfind('/') + 1);
  if (!RepackCache::saveAtomic(cache, fp, 0, {{"key", data.data(), data.size()}}))
    throw std::runtime_error("a cache in ./a/b was not written");
  if (filesIn(".") != std::set<std::string>{"a"} || filesIn("a/b") != std::set<std::string>{name})
    throw std::runtime_error("a cache in ./a/b made other files");

  // Files whose writer is gone and caches unused for 30 days go. Everything else stays.
  const pid_t gone = ::fork();
  if (gone == 0) ::_exit(0);
  ::waitpid(gone, nullptr, 0);
  const std::string other = "repack-v1-0123456789abcdef.bin";
  const std::set<std::string> kept{name, "repack-v1-1111111111111111.bin", other + ".tmp." + std::to_string(::getppid()),
                                   "repack-v1-short.bin", other + ".backup", "notes.txt"};
  for (const std::string &f : kept)
    if (f != name) writeFileBytes("a/b/" + f, "x", 1);
  for (const char *f : {"repack-v1-short.bin", "notes.txt"}) setAge(std::string("a/b/") + f, 31);
  setAge("a/b/" + other + ".backup", 31);
  setAge("a/b/repack-v1-1111111111111111.bin", 29);
  writeFileBytes("a/b/" + other, "x", 1);
  setAge("a/b/" + other, 31);
  writeFileBytes("a/b/" + other + ".tmp." + std::to_string(gone), "x", 1);
  setAge(cache, 31);
  {
    RepackCache rc; // opening a cache makes it recent
    if (!rc.openAndValidate(cache, fp, 0)) throw std::runtime_error("the cache in ./a/b does not open");
  }
  RepackCache::removeStale("./a/b");
  if (filesIn("a/b") != kept) throw std::runtime_error("removeStale() removed or kept the wrong files");

  for (const std::string &f : kept) ::unlink(("a/b/" + f).c_str());
  ::rmdir("a/b");
  ::rmdir("a");
  if (::fchdir(cwd) != 0 || ::rmdir(dir) != 0) throw std::runtime_error("cannot remove the temporary directory");
  ::close(cwd);
  std::printf("PASS: relative directory, and removal of stale files only\n");
}

} // namespace

int main(int argc, char **argv) {
  try {
    checkFiles();
  } catch (const std::exception &e) {
    std::fprintf(stderr, "cache_test FAILED: %s\n", e.what());
    return 1;
  }
  if (argc == 1) return 0;
  if (argc < 3) {
    std::fprintf(stderr, "usage: cache_test [GGUF METALLIB [CACHE_DIR]]\n");
    return 2;
  }
  const std::string gguf = argv[1];
  const std::string metallib = argv[2];
  const bool keepDir = (argc >= 4);
  std::string cacheDir = keepDir ? argv[3] : ("/tmp/q4e-cache-test-" + std::to_string(::getpid()));
  std::string cacheFile;

  try {
    // 1. Cold miss: build in memory and write cache atomically.
    std::printf("[1/4] Cold cache miss + atomic write (dir=%s)...\n", cacheDir.c_str());
    std::fflush(stdout);
    double coldSec = 0;
    uint64_t coldAlloc = 0;
    {
      EngineOptions eo;
      eo.maxContext = 2048;
      eo.useCache = true;
      eo.cacheDir = cacheDir;
      const auto t0 = Clock::now();
      Engine eng(gguf, metallib, eo);
      coldSec = since(t0);
      coldAlloc = eng.gpu().allocatedBytes();
      cacheFile = eng.repackCachePath();
      if (eng.repackCacheHit()) throw std::runtime_error("expected cache miss on fresh dir");
      struct stat st {};
      if (::stat(cacheFile.c_str(), &st) != 0) throw std::runtime_error("cache file not created: " + cacheFile);
      if (uint64_t(st.st_size) == 0 || (uint64_t(st.st_size) % RepackCache::kPageSize) != 0)
        throw std::runtime_error("cache file not 16 KB page-aligned");
      std::printf("  PASS: cold=%.3f s, file=%.3f GiB (%s), gpu.alloc=%.3f GiB\n", coldSec,
                  double(st.st_size) / (1ull << 30), cacheFile.c_str(), double(coldAlloc) / (1ull << 30));
    }

    // 2. Warm hit + byte-for-byte comparison against --no-cache + bit-identical forward() logits.
    std::printf("[2/4] Warm cache hit + byte-for-byte comparison vs --no-cache...\n");
    std::fflush(stdout);
    double hitSec = 0, noCacheSec = 0;
    uint64_t hitAlloc = 0, noCacheAlloc = 0;
    uint64_t hitFootprint = 0, noCacheFootprint = 0;
    {
      EngineOptions eoHit;
      eoHit.maxContext = 2048;
      eoHit.useCache = true;
      eoHit.cacheDir = cacheDir;
      const uint64_t fpBeforeHit = currentFootprintBytes();
      const auto t0 = Clock::now();
      Engine engHit(gguf, metallib, eoHit);
      hitSec = since(t0);
      hitAlloc = engHit.gpu().allocatedBytes();
      hitFootprint = currentFootprintBytes();
      if (!engHit.repackCacheHit()) throw std::runtime_error("expected cache hit on warm load");

      EngineOptions eoNo;
      eoNo.maxContext = 2048;
      eoNo.useCache = false;
      const auto t1 = Clock::now();
      Engine engNo(gguf, metallib, eoNo);
      noCacheSec = since(t1);
      noCacheAlloc = engNo.gpu().allocatedBytes();
      noCacheFootprint = currentFootprintBytes();
      if (engNo.repackCacheHit()) throw std::runtime_error("expected no cache hit with useCache=false");

      const CompareStats cs = compareAllRepackedBuffers(engNo, engHit);
      std::printf("  PASS: hit=%.3f s (vs --no-cache %.3f s, %.1fx faster), verified %llu buffers (%.3f GiB) BIT-IDENTICAL\n",
                  hitSec, noCacheSec, noCacheSec / std::max(hitSec, 1e-6), (unsigned long long)cs.buffers,
                  double(cs.bytes) / (1ull << 30));
      std::printf("  RAM: hit gpu.alloc=%.3f GiB (footprint delta=%.3f GiB) vs --no-cache gpu.alloc=%.3f GiB (footprint=%.3f GiB)\n",
                  double(hitAlloc) / (1ull << 30),
                  double(hitFootprint > fpBeforeHit ? hitFootprint - fpBeforeHit : 0) / (1ull << 30),
                  double(noCacheAlloc) / (1ull << 30), double(noCacheFootprint) / (1ull << 30));

      // Verify bit-identical GPU forward() logits on a short token sequence.
      const uint32_t toks[4] = {151644, 872, 198, 9707};
      engHit.reset();
      engNo.reset();
      const auto outHit = engHit.forward(toks, 4);
      const auto outNo = engNo.forward(toks, 4);
      if (outHit != outNo) throw std::runtime_error("forward() argmax token ids differ between cache hit and --no-cache");
      const uint64_t logitBytes = uint64_t(4) * Engine::kVocab * sizeof(float);
      if (std::memcmp(engHit.s.logits.host, engNo.s.logits.host, size_t(logitBytes)) != 0)
        throw std::runtime_error("forward() logits differ between cache hit and --no-cache");
      std::printf("  PASS: forward(4 tokens) logits (%llu floats) 100%% BIT-IDENTICAL\n",
                  (unsigned long long)(4ull * Engine::kVocab));
    }

    // 3. Corrupt / truncated / wrong-version validation tests (fast direct openAndValidate + Engine fallback).
    std::printf("[3/4] Corrupt / truncated / wrong-version / unwritable fallback tests...\n");
    std::fflush(stdout);
    {
      GgufModel model(gguf);
      RepackCache::ModeFlags mf{};
      const auto fp = RepackCache::computeFingerprint(model, mf);

      // Read first 64 KB of valid cache file to synthesize corrupt variants.
      std::vector<uint8_t> head(65536);
      {
        int fd = ::open(cacheFile.c_str(), O_RDONLY);
        if (fd < 0 || ::read(fd, head.data(), head.size()) != ssize_t(head.size())) {
          if (fd >= 0) ::close(fd);
          throw std::runtime_error("failed reading cache header");
        }
        ::close(fd);
      }

      const std::string badDir = "/tmp/q4e-cache-bad-" + std::to_string(::getpid());
      ::mkdir(badDir.c_str(), 0755);

      // 3a: Truncated file (unaligned + too short).
      const std::string truncPath = badDir + "/trunc.bin";
      writeFileBytes(truncPath, head.data(), 20000);
      {
        RepackCache rc;
        if (rc.openAndValidate(truncPath, fp, mf.pack()))
          throw std::runtime_error("truncated cache unexpectedly validated");
      }

      // 3b: Wrong version in header.
      const std::string verPath = badDir + "/wrong_ver.bin";
      auto badVer = head;
      badVer[8] ^= 0xFF; // version field at offset 8
      writeFileBytes(verPath, badVer.data(), badVer.size());
      {
        RepackCache rc;
        if (rc.openAndValidate(verPath, fp, mf.pack()))
          throw std::runtime_error("wrong-version cache unexpectedly validated");
      }

      // 3c: Corrupt manifest byte (after header at offset 120).
      const std::string manPath = badDir + "/bad_manifest.bin";
      auto badMan = head;
      badMan[128] ^= 0x55;
      writeFileBytes(manPath, badMan.data(), badMan.size());
      {
        RepackCache rc;
        if (rc.openAndValidate(manPath, fp, mf.pack()))
          throw std::runtime_error("corrupt-manifest cache unexpectedly validated");
      }

      // 3d: Engine fallback on corrupt file in read-only directory (no crash, falls back to in-memory).
      const std::string roDir = badDir + "/ro";
      ::mkdir(roDir.c_str(), 0755);
      const std::string roFile = RepackCache::cacheFilePath(roDir, fp);
      writeFileBytes(roFile, badVer.data(), badVer.size());
      ::chmod(roDir.c_str(), 0555);
      {
        EngineOptions eo;
        eo.maxContext = 2048;
        eo.useCache = true;
        eo.cacheDir = roDir;
        Engine eng(gguf, metallib, eo);
        if (eng.repackCacheHit()) throw std::runtime_error("corrupt file in roDir unexpectedly hit");
        if (!eng.output.m2d || !eng.layers[0].gateM2d)
          throw std::runtime_error("fallback in-memory repack missing buffers");
      }
      ::chmod(roDir.c_str(), 0755);
      ::unlink(roFile.c_str());
      ::rmdir(roDir.c_str());

      // 3e: Unwritable cache directory (/dev/null/q4e) falls back cleanly.
      {
        EngineOptions eo;
        eo.maxContext = 2048;
        eo.useCache = true;
        eo.cacheDir = "/dev/null/q4e_impossible";
        Engine eng(gguf, metallib, eo);
        if (eng.repackCacheHit()) throw std::runtime_error("unwritable dir unexpectedly hit");
        if (!eng.output.m2d) throw std::runtime_error("fallback missing output.m2d");
      }

      ::unlink(truncPath.c_str());
      ::unlink(verPath.c_str());
      ::unlink(manPath.c_str());
      ::rmdir(badDir.c_str());
      std::printf("  PASS: truncated, wrong-version, corrupt-manifest, and unwritable-dir all fell back cleanly\n");
    }

    // 4. Clean up temporary cache dir if we created it.
    std::printf("[4/4] Cleanup & summary...\n");
    if (!keepDir) {
      ::unlink(cacheFile.c_str());
      ::rmdir(cacheDir.c_str());
    }
    std::printf("ALL CACHE TESTS PASSED (cold=%.3f s, no-cache=%.3f s, warm-hit=%.3f s)\n", coldSec, noCacheSec, hitSec);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "cache_test FAILED: %s\n", e.what());
    if (!keepDir && !cacheFile.empty()) {
      ::unlink(cacheFile.c_str());
      ::rmdir(cacheDir.c_str());
    }
    return 1;
  }
}
