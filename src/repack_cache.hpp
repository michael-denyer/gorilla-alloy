#pragma once

#include "gguf.hpp"
#include "gpu.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4e {

// Persistent, 16 KB page-aligned on-disk cache for lossless target weight repacks
// (DenseM2d, MoeNativePlanes, ExpertQ4, routerBf16, hc_inject, and dense tileView).
// On a cache hit, the file is mmapped (PROT_READ, MAP_SHARED) and wrapped via
// Gpu::wrap() / newBufferWithBytesNoCopy with zero copy and zero anonymous RAM.
class RepackCache {
public:
  static constexpr uint64_t kPageSize = 16384; // Apple Silicon VM page size
  // Of the file's format, and of what computeFingerprint() does not cover: the router's and the F32
  // injection rows' layout.
  static constexpr uint32_t kVersion = 1;

  struct ModeFlags {
    bool useM2d = true;
    bool useQ4 = true;
    bool useM2dMoe = true;
    bool fuseSharedM2d = true;
    bool useTile = true;
    bool groupExperts = true;

    uint32_t pack() const {
      return (uint32_t(useM2d) << 0) | (uint32_t(useQ4) << 1) | (uint32_t(useM2dMoe) << 2) |
             (uint32_t(fuseSharedM2d) << 3) | (uint32_t(useTile) << 4) | (uint32_t(groupExperts) << 5);
    }
  };

  struct EntryMeta {
    uint64_t byteOffset = 0;
    uint64_t byteSize = 0;
    uint64_t aux0 = 0;
    uint64_t aux1 = 0;
    uint32_t aux2 = 0;
    uint32_t aux3 = 0;
  };

  struct WriteItem {
    std::string key;
    const uint8_t *data = nullptr;
    uint64_t byteSize = 0;
    uint64_t aux0 = 0;
    uint64_t aux1 = 0;
    uint32_t aux2 = 0;
    uint32_t aux3 = 0;
  };

  RepackCache() = default;
  ~RepackCache();
  RepackCache(const RepackCache &) = delete;
  RepackCache &operator=(const RepackCache &) = delete;

  // Resolves whether caching is enabled and the cache directory.
  // Returns empty string if caching is disabled or no directory can be resolved.
  static std::string resolveCacheDir(bool useCacheOpt, const std::string &cacheDirOpt);

  // Computes the deterministic 256-bit fingerprint over schema version, what this build's packers
  // make of a fixed tile, mode flags, GGUF shard sizes+mtimes, and all GGUF tensor metadata.
  static std::array<uint8_t, 32> computeFingerprint(const GgufModel &model, const ModeFlags &flags);

  // Returns `<cacheDir>/repack-v1-<16hex>.bin`.
  static std::string cacheFilePath(const std::string &cacheDir, const std::array<uint8_t, 32> &fingerprint);

  // Step 1: Opens, validates header/manifest/SHA-256, and mmaps an existing cache file (no Metal buffers yet).
  // Safe to call close() if entry-level validation fails before wrapIntoGpu().
  bool openAndValidate(const std::string &path, const std::array<uint8_t, 32> &fingerprint, uint32_t modeFlags);

  // Removes what earlier runs left in `cacheDir`: files whose writer died before it finished, and
  // caches that no build has opened for 30 days (openAndValidate() renews a file's time).
  static void removeStale(const std::string &cacheDir);

  // Checks if `key` exists in the validated manifest and returns its metadata (before wrapIntoGpu()).
  bool peek(const std::string &key, EntryMeta &outMeta) const;

  // Step 2: Wraps the validated mmap into Metal buffer slice(s) via Gpu::wrap() / newBufferWithBytesNoCopy.
  // Once called, close() must not run before `gpu` is destroyed.
  bool wrapIntoGpu(Gpu &gpu);

  // Looks up a cached entry by key after wrapIntoGpu(). Returns true if found and populates `outView`
  // (empty if byteSize==0) and `outMeta`.
  bool lookup(const std::string &key, BufView &outView, EntryMeta &outMeta) const;

  // Atomically writes all items to `path` via `<path>.tmp.<pid>` + fsync + rename.
  // Gracefully returns false (and cleans up temp file) on any I/O, permission, or disk-space error.
  static bool saveAtomic(const std::string &path, const std::array<uint8_t, 32> &fingerprint, uint32_t modeFlags,
                         const std::vector<WriteItem> &items, uint64_t *outBytesWritten = nullptr);

  // Releases the mmap and fd. Must only be called after any MTLBuffers wrapping it are destroyed,
  // or if no MTLBuffers were created yet.
  void close();

  bool loaded() const { return base_ != nullptr; }
  const std::string &path() const { return path_; }
  uint64_t fileSize() const { return fileSize_; }
  size_t entryCount() const { return entries_.size(); }

private:
  struct Key128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool operator==(const Key128 &o) const { return lo == o.lo && hi == o.hi; }
  };
  struct Key128Hash {
    size_t operator()(const Key128 &k) const noexcept { return size_t(k.lo ^ (k.hi * 0x9e3779b97f4a7c15ull)); }
  };
  struct MappedSlice {
    uint64_t start = 0;
    uint64_t end = 0;
    BufView view{};
  };

  static Key128 hashKey(const std::string &key);

  std::string path_;
  int fd_ = -1;
  uint8_t *base_ = nullptr;
  uint64_t fileSize_ = 0;
  std::vector<MappedSlice> slices_;
  std::unordered_map<Key128, EntryMeta, Key128Hash> entries_;
};

} // namespace q4e
