#include "repack_cache.hpp"

#include "dense_m2d_pack.hpp"
#include "hc_inject_pack.hpp"
#include "moe_pack.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <random>
#include <regex>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <unistd.h>

namespace q4e {

namespace {

constexpr char kMagic[8] = {'Q', '4', 'E', 'C', 'A', 'C', 'H', 'E'};
constexpr uint32_t kMaxEntries = 65536;
constexpr uint64_t kDiskHeadroomBytes = 512ull << 20; // 512 MiB safety margin
constexpr time_t kUnusedSeconds = 30 * 24 * 3600;

struct DiskHeader {
  char magic[8];
  uint32_t version;
  uint32_t headerSize;
  uint32_t entrySize;
  uint32_t entryCount;
  uint32_t reserved1;
  uint32_t reserved0;
  uint8_t fingerprint[32];
  uint64_t totalFileSize;
  uint64_t manifestOffset;
  uint64_t payloadOffset;
  uint8_t manifestSha256[32];
};

struct DiskEntry {
  uint64_t keyLo;
  uint64_t keyHi;
  uint64_t byteOffset;
  uint64_t byteSize;
  uint64_t aux0;
  uint64_t aux1;
  uint32_t aux2;
  uint32_t aux3;
};

static_assert(sizeof(DiskHeader) == 120);
static_assert(sizeof(DiskEntry) == 56);

uint64_t alignUpPage(uint64_t x) {
  return (x + RepackCache::kPageSize - 1) & ~(RepackCache::kPageSize - 1);
}

void shaUpdateU32(CC_SHA256_CTX &ctx, uint32_t v) { CC_SHA256_Update(&ctx, &v, sizeof(v)); }
void shaUpdateU64(CC_SHA256_CTX &ctx, uint64_t v) { CC_SHA256_Update(&ctx, &v, sizeof(v)); }
void shaUpdateI64(CC_SHA256_CTX &ctx, int64_t v) { CC_SHA256_Update(&ctx, &v, sizeof(v)); }
void shaUpdateStr(CC_SHA256_CTX &ctx, const std::string &s) {
  shaUpdateU64(ctx, uint64_t(s.size()));
  if (!s.empty()) CC_SHA256_Update(&ctx, s.data(), CC_LONG(s.size()));
}

// Hashes what this build's packers make of the same made-up weights, so that a cache with another
// layout has another fingerprint. Two tiles, super-blocks and experts show their order as well.
void shaUpdatePackers(CC_SHA256_CTX &ctx) {
  constexpr uint32_t K = 512, N = 128, E = 2;
  constexpr uint64_t kPlane = uint64_t(K) * N * E * 2; // no plane takes more than BF16 does
  std::vector<uint8_t> src(kPlane), dst(3 * kPlane);
  std::minstd_rand random(1);
  for (uint8_t &b : src) b = uint8_t(random() >> 16);
  Tensor t{};
  t.dims = {K, N, E};
  t.data = src.data();
  auto update = [&] {
    CC_SHA256_Update(&ctx, dst.data(), CC_LONG(dst.size()));
    std::fill(dst.begin(), dst.end(), 0);
  };
  for (GgmlType ty : {GgmlType::Q8_0, GgmlType::IQ4_XS, GgmlType::Q5_K, GgmlType::Q6_K, GgmlType::BF16}) {
    t.type = ty;
    denseM2dPackTileRange(uint32_t(ty), src.data(), dst.data(), dst.data() + kPlane, dst.data() + 2 * kPlane, K,
                          t.rowBytes(), 0, N / 64);
    update();
  }
  for (GgmlType ty : {GgmlType::IQ2_XS, GgmlType::IQ2_S, GgmlType::IQ3_XXS, GgmlType::IQ3_S, GgmlType::Q5_K,
                      GgmlType::Q6_K, GgmlType::IQ4_XS}) {
    t.type = ty;
    repackMoeNativeRange(t, dst.data(), dst.data() + kPlane, dst.data() + 2 * kPlane, 0, E);
    update();
  }
  packHcInjectQ8(src.data(), 256 * 34, dst.data());
  update();
  t.type = GgmlType::Q6_K;
  for (uint64_t at = 208; at < N * t.rowBytes(); at += 210) src[at + 1] = 0x10; // a finite scale in each block
  q6UpperErrorNorms(src.data(), t.rowBytes(), 0, N, reinterpret_cast<float *>(dst.data()));
  update();
}

bool mkdirParents(const std::string &dir, std::string &reason) {
  if (dir.empty()) {
    reason = "empty path";
    return false;
  }
  std::string cur;
  cur.reserve(dir.size());
  size_t i = 0;
  if (dir[0] == '/') {
    cur.push_back('/');
    i = 1;
  }
  while (i < dir.size()) {
    const size_t slash = dir.find('/', i);
    const size_t end = (slash == std::string::npos) ? dir.size() : slash;
    if (end > i) {
      if (!cur.empty() && cur.back() != '/') cur.push_back('/');
      cur.append(dir, i, end - i);
      if (::mkdir(cur.c_str(), 0700) != 0 && errno != EEXIST) {
        reason = std::strerror(errno);
        return false;
      }
    }
    if (slash == std::string::npos) break;
    i = slash + 1;
  }
  struct stat st {};
  if (::stat(dir.c_str(), &st) != 0) {
    reason = std::strerror(errno);
    return false;
  }
  if (!S_ISDIR(st.st_mode)) {
    reason = "not a directory";
    return false;
  }
  if (st.st_uid != ::geteuid()) {
    reason = "directory is owned by another user";
    return false;
  }
  if ((st.st_mode & 0002) != 0) {
    reason = "directory is world-writable";
    return false;
  }
  return true;
}

bool writeAll(int fd, const uint8_t *buf, uint64_t len) {
  constexpr uint64_t kChunk = 16ull << 20; // 16 MiB chunks
  uint64_t off = 0;
  while (off < len) {
    const size_t n = size_t(std::min<uint64_t>(kChunk, len - off));
    const ssize_t w = ::write(fd, buf + off, n);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (w == 0) return false;
    off += uint64_t(w);
  }
  return true;
}

bool writeZeros(int fd, uint64_t len) {
  static const uint8_t zeros[RepackCache::kPageSize] = {};
  while (len > 0) {
    const uint64_t n = std::min<uint64_t>(len, sizeof(zeros));
    if (!writeAll(fd, zeros, n)) return false;
    len -= n;
  }
  return true;
}

std::string parentDir(const std::string &path) {
  const size_t slash = path.rfind('/');
  if (slash == std::string::npos) return ".";
  if (slash == 0) return "/";
  return path.substr(0, slash);
}

} // namespace

RepackCache::~RepackCache() { close(); }

void RepackCache::close() {
  slices_.clear();
  entries_.clear();
  if (base_) {
    ::munmap(base_, fileSize_);
    base_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  fileSize_ = 0;
  path_.clear();
}

RepackCache::Key128 RepackCache::hashKey(const std::string &key) {
  uint8_t digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(key.data(), CC_LONG(key.size()), digest);
  Key128 out{};
  std::memcpy(&out.lo, digest, 8);
  std::memcpy(&out.hi, digest + 8, 8);
  return out;
}

std::string RepackCache::resolveCacheDir(bool useCacheOpt, const std::string &cacheDirOpt) {
  if (!useCacheOpt) return {};
  for (const char *var : {"GORILLA_ALLOY_NO_CACHE", "MAC_ALLOY_NO_CACHE", "Q4E_NO_CACHE"}) {
    if (const char *no = std::getenv(var); no && (no[0] == '1' || std::strcmp(no, "true") == 0)) return {};
  }
  if (!cacheDirOpt.empty()) return cacheDirOpt;
  for (const char *var : {"GORILLA_ALLOY_CACHE_DIR", "MAC_ALLOY_CACHE_DIR", "Q4E_CACHE_DIR"}) {
    if (const char *envDir = std::getenv(var); envDir && envDir[0]) return envDir;
  }
  if (const char *home = std::getenv("HOME"); home && home[0]) return std::string(home) + "/.cache/gorilla-alloy";
  return {};
}

std::array<uint8_t, 32> RepackCache::computeFingerprint(const GgufModel &model) {
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  static const char kDomain[] = "q4e-repack-cache-v1";
  CC_SHA256_Update(&ctx, kDomain, CC_LONG(sizeof(kDomain)));
  shaUpdateU32(ctx, kVersion);
  shaUpdateU64(ctx, kPageSize);

  shaUpdatePackers(ctx);

  // Hash GGUF shard sizes and mtimes.
  shaUpdateU64(ctx, uint64_t(model.files.size()));
  for (const MappedFile &f : model.files) {
    shaUpdateU64(ctx, f.size);
    struct stat st {};
    if (f.fd >= 0 && ::fstat(f.fd, &st) == 0) {
      shaUpdateI64(ctx, int64_t(st.st_mtimespec.tv_sec));
      shaUpdateI64(ctx, int64_t(st.st_mtimespec.tv_nsec));
    } else {
      shaUpdateI64(ctx, 0);
      shaUpdateI64(ctx, 0);
    }
  }

  // Hash all GGUF tensor metadata (std::map is sorted by name).
  shaUpdateU64(ctx, uint64_t(model.tensors.size()));
  for (const auto &[name, t] : model.tensors) {
    shaUpdateStr(ctx, name);
    shaUpdateU32(ctx, uint32_t(t.type));
    shaUpdateU32(ctx, t.file);
    shaUpdateU64(ctx, t.offset);
    shaUpdateU64(ctx, t.bytes);
    shaUpdateU64(ctx, uint64_t(t.dims.size()));
    for (uint64_t d : t.dims) shaUpdateU64(ctx, d);
  }

  std::array<uint8_t, 32> out{};
  CC_SHA256_Final(out.data(), &ctx);
  return out;
}

std::string RepackCache::cacheFilePath(const std::string &cacheDir, const std::array<uint8_t, 32> &fingerprint) {
  char hex[17];
  for (int i = 0; i < 8; ++i) std::snprintf(hex + i * 2, 3, "%02x", fingerprint[i]);
  hex[16] = '\0';
  if (!cacheDir.empty() && cacheDir.back() == '/') return cacheDir + "repack-v1-" + hex + ".bin";
  return cacheDir + "/repack-v1-" + hex + ".bin";
}

bool RepackCache::openAndValidate(const std::string &path, const std::array<uint8_t, 32> &fingerprint) {
  close();
  int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
  if (fd < 0) return false;

  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() || (st.st_mode & 0022) != 0 ||
      st.st_size < off_t(kPageSize) || (uint64_t(st.st_size) % kPageSize) != 0) {
    ::close(fd);
    return false;
  }
  const uint64_t fsize = uint64_t(st.st_size);
  void *p = ::mmap(nullptr, size_t(fsize), PROT_READ, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) {
    ::close(fd);
    return false;
  }

  fd_ = fd;
  base_ = static_cast<uint8_t *>(p);
  fileSize_ = fsize;
  path_ = path;

  DiskHeader hdr{};
  std::memcpy(&hdr, base_, sizeof(hdr));
  if (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0 || hdr.version != kVersion ||
      hdr.headerSize != sizeof(DiskHeader) || hdr.entrySize != sizeof(DiskEntry) || hdr.entryCount > kMaxEntries ||
      std::memcmp(hdr.fingerprint, fingerprint.data(), 32) != 0 ||
      hdr.totalFileSize != fsize || hdr.manifestOffset != sizeof(DiskHeader)) {
    close();
    return false;
  }

  const uint64_t manifestBytes = uint64_t(hdr.entryCount) * sizeof(DiskEntry);
  if (hdr.manifestOffset + manifestBytes > fsize) {
    close();
    return false;
  }
  const uint64_t expectedPayloadOff = alignUpPage(hdr.manifestOffset + manifestBytes);
  if (hdr.payloadOffset != expectedPayloadOff || hdr.payloadOffset > fsize) {
    close();
    return false;
  }

  uint8_t manifestHash[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(base_ + hdr.manifestOffset, CC_LONG(manifestBytes), manifestHash);
  if (std::memcmp(manifestHash, hdr.manifestSha256, 32) != 0) {
    close();
    return false;
  }

  std::vector<DiskEntry> diskEntries(hdr.entryCount);
  if (manifestBytes > 0) std::memcpy(diskEntries.data(), base_ + hdr.manifestOffset, size_t(manifestBytes));

  std::vector<std::pair<uint64_t, uint64_t>> usedSpans;
  usedSpans.reserve(hdr.entryCount);
  entries_.reserve(hdr.entryCount);
  for (const DiskEntry &de : diskEntries) {
    if (de.byteSize > 0) {
      if (de.byteOffset < hdr.payloadOffset || (de.byteOffset % kPageSize) != 0 || de.byteOffset > fsize ||
          de.byteSize > fsize - de.byteOffset) {
        close();
        return false;
      }
      const uint64_t end = alignUpPage(de.byteOffset + de.byteSize);
      if (end < de.byteOffset + de.byteSize || end > fsize) {
        close();
        return false;
      }
      usedSpans.push_back({de.byteOffset, end});
    }
    const Key128 k{de.keyLo, de.keyHi};
    EntryMeta em{de.byteOffset, de.byteSize, de.aux0, de.aux1, de.aux2};
    if (!entries_.emplace(k, em).second) {
      close();
      return false;
    }
  }
  std::sort(usedSpans.begin(), usedSpans.end());
  for (size_t i = 1; i < usedSpans.size(); ++i) {
    if (usedSpans[i].first < usedSpans[i - 1].second) {
      close();
      return false;
    }
  }
  ::futimes(fd_, nullptr); // in use, see removeStale()
  return true;
}

void RepackCache::removeStale(const std::string &cacheDir) {
  static const std::regex ours("repack-v[0-9]+-[0-9a-f]{16}\\.bin(\\.tmp\\.([0-9]{1,9})(?:\\.[A-Za-z0-9]{6})?)?");
  DIR *dir = ::opendir(cacheDir.c_str());
  if (!dir) return;
  while (const dirent *entry = ::readdir(dir)) {
    std::cmatch name;
    if (!std::regex_match(entry->d_name, name, ours)) continue;
    const std::string path = cacheDir + "/" + entry->d_name;
    struct stat st {};
    if (::lstat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
    const pid_t pid = name[2].matched ? pid_t(std::stoi(name[2])) : 0;
    const bool stale = name[2].matched ? pid > 0 && ::kill(pid, 0) != 0 && errno == ESRCH
                                       : ::time(nullptr) - st.st_mtime > kUnusedSeconds;
    if (stale) ::unlink(path.c_str());
  }
  ::closedir(dir);
}

bool RepackCache::peek(const std::string &key, EntryMeta &outMeta) const {
  auto it = entries_.find(hashKey(key));
  if (it == entries_.end()) return false;
  outMeta = it->second;
  return true;
}

bool RepackCache::wrapIntoGpu(Gpu &gpu) {
  if (!base_) return false;
  std::vector<std::pair<uint64_t, uint64_t>> spans;
  spans.reserve(entries_.size());
  for (const auto &[k, em] : entries_) {
    (void)k;
    if (em.byteSize > 0) spans.push_back({em.byteOffset, alignUpPage(em.byteOffset + em.byteSize)});
  }
  if (spans.empty()) return true;

  std::sort(spans.begin(), spans.end());
  id<MTLDevice> dev = gpu.device();
  const uint64_t maxBuf = uint64_t([dev maxBufferLength]) & ~(kPageSize - 1);
  if (maxBuf < kPageSize) return false;

  // Plan slices first so we know no single entry exceeds maxBuf before creating any MTLBuffer.
  std::vector<std::pair<uint64_t, uint64_t>> planned;
  uint64_t sliceStart = spans.front().first;
  uint64_t sliceEnd = spans.front().second;
  if (sliceEnd - sliceStart > maxBuf) return false;
  for (size_t i = 1; i < spans.size(); ++i) {
    const uint64_t s = spans[i].first;
    const uint64_t e = spans[i].second;
    if (e - s > maxBuf) return false;
    if (e - sliceStart > maxBuf) {
      planned.push_back({sliceStart, sliceEnd});
      sliceStart = s;
      sliceEnd = e;
    } else {
      sliceEnd = std::max(sliceEnd, e);
    }
  }
  planned.push_back({sliceStart, sliceEnd});

  std::vector<MappedSlice> wrapped;
  wrapped.reserve(planned.size());
  for (const auto &[s, e] : planned) {
    if (e <= s || e > fileSize_) {
      for (const MappedSlice &sl : wrapped) gpu.untrack(sl.view);
      return false;
    }
    try {
      BufView bv = gpu.wrap(base_ + s, e - s);
      wrapped.push_back({s, e, bv});
    } catch (...) {
      for (const MappedSlice &sl : wrapped) gpu.untrack(sl.view);
      return false;
    }
  }
  slices_ = std::move(wrapped);
  ::madvise(base_, size_t(fileSize_), MADV_WILLNEED);
  return true;
}

bool RepackCache::lookup(const std::string &key, BufView &outView, EntryMeta &outMeta) const {
  auto it = entries_.find(hashKey(key));
  if (it == entries_.end()) return false;
  outMeta = it->second;
  if (outMeta.byteSize == 0) {
    outView = {};
    return true;
  }
  for (const MappedSlice &sl : slices_) {
    if (outMeta.byteOffset >= sl.start && outMeta.byteOffset + outMeta.byteSize <= sl.end) {
      const uint64_t rel = outMeta.byteOffset - sl.start;
      outView = {sl.view.buffer, sl.view.offset + rel, base_ + outMeta.byteOffset, outMeta.byteSize};
      return true;
    }
  }
  return false;
}

bool RepackCache::saveAtomic(const std::string &path, const std::array<uint8_t, 32> &fingerprint,
                             const std::vector<WriteItem> &items, uint64_t *outBytesWritten) {
  if (path.empty() || items.size() > kMaxEntries) return false;
  const std::string dir = parentDir(path);
  std::string dirErr;
  if (!mkdirParents(dir, dirErr)) {
    std::fprintf(stderr, "gorilla-alloy: repack cache: cannot create directory %s: %s\n", dir.c_str(), dirErr.c_str());
    return false;
  }

  const uint64_t manifestOffset = sizeof(DiskHeader);
  const uint64_t manifestBytes = uint64_t(items.size()) * sizeof(DiskEntry);
  const uint64_t payloadOffset = alignUpPage(manifestOffset + manifestBytes);

  std::vector<DiskEntry> entries;
  entries.reserve(items.size());
  uint64_t cursor = payloadOffset;
  for (const WriteItem &it : items) {
    const Key128 k = hashKey(it.key);
    DiskEntry de{};
    de.keyLo = k.lo;
    de.keyHi = k.hi;
    de.byteSize = it.byteSize;
    de.aux0 = it.aux0;
    de.aux1 = it.aux1;
    de.aux2 = it.aux2;
    if (it.byteSize > 0) {
      uint64_t nextEnd = 0;
      if (__builtin_add_overflow(cursor, it.byteSize, &nextEnd)) return false;
      de.byteOffset = cursor;
      cursor = alignUpPage(nextEnd);
      if (cursor < nextEnd) return false;
    } else {
      de.byteOffset = 0;
    }
    entries.push_back(de);
  }
  const uint64_t totalFileSize = cursor;

  struct statvfs vfs {};
  if (::statvfs(dir.c_str(), &vfs) == 0) {
    const uint64_t avail = uint64_t(vfs.f_bavail) * uint64_t(vfs.f_frsize);
    uint64_t needed = 0;
    if (__builtin_add_overflow(totalFileSize, kDiskHeadroomBytes, &needed) || avail < needed) {
      std::fprintf(stderr,
                   "gorilla-alloy: repack cache: skipping write (need %.2f GiB + headroom, only %.2f GiB free in %s)\n",
                   double(totalFileSize) / (1ull << 30), double(avail) / (1ull << 30), dir.c_str());
      return false;
    }
  }

  DiskHeader hdr{};
  std::memcpy(hdr.magic, kMagic, sizeof(kMagic));
  hdr.version = kVersion;
  hdr.headerSize = sizeof(DiskHeader);
  hdr.entrySize = sizeof(DiskEntry);
  hdr.entryCount = uint32_t(entries.size());
  hdr.reserved1 = 0;
  hdr.reserved0 = 0;
  std::memcpy(hdr.fingerprint, fingerprint.data(), 32);
  hdr.totalFileSize = totalFileSize;
  hdr.manifestOffset = manifestOffset;
  hdr.payloadOffset = payloadOffset;
  static const uint8_t kEmptyByte = 0;
  CC_SHA256(entries.empty() ? &kEmptyByte : reinterpret_cast<const uint8_t *>(entries.data()), CC_LONG(manifestBytes),
            hdr.manifestSha256);

  std::string tmpPath = path + ".tmp." + std::to_string(::getpid()) + ".XXXXXX";
  std::vector<char> tmpl(tmpPath.begin(), tmpPath.end());
  tmpl.push_back('\0');
  int fd = ::mkstemp(tmpl.data());
  if (fd < 0) {
    std::fprintf(stderr, "gorilla-alloy: repack cache: cannot create temp file for %s: %s\n", path.c_str(),
                 std::strerror(errno));
    return false;
  }
  tmpPath.assign(tmpl.data());
  ::fchmod(fd, 0600);

  auto fail = [&](int err = -1) -> bool {
    const int saved = err >= 0 ? err : errno;
    ::close(fd);
    ::unlink(tmpPath.c_str());
    std::fprintf(stderr, "gorilla-alloy: repack cache: write failed for %s: %s\n", tmpPath.c_str(),
                 saved ? std::strerror(saved) : "short write");
    return false;
  };

  if (!writeAll(fd, reinterpret_cast<const uint8_t *>(&hdr), sizeof(hdr))) return fail();
  if (manifestBytes > 0 && !writeAll(fd, reinterpret_cast<const uint8_t *>(entries.data()), manifestBytes))
    return fail();
  if (!writeZeros(fd, payloadOffset - (manifestOffset + manifestBytes))) return fail();

  for (size_t i = 0; i < items.size(); ++i) {
    const WriteItem &it = items[i];
    if (it.byteSize == 0) continue;
    if (!it.data) return fail(EINVAL);
    if (!writeAll(fd, it.data, it.byteSize)) return fail();
    const uint64_t padded = alignUpPage(it.byteSize);
    if (padded > it.byteSize && !writeZeros(fd, padded - it.byteSize)) return fail();
  }

  if (::fcntl(fd, F_FULLFSYNC) != 0 && ::fsync(fd) != 0) return fail();
  if (::close(fd) != 0) {
    const int saved = errno;
    ::unlink(tmpPath.c_str());
    std::fprintf(stderr, "gorilla-alloy: repack cache: close failed for %s: %s\n", tmpPath.c_str(), std::strerror(saved));
    return false;
  }
  if (::rename(tmpPath.c_str(), path.c_str()) != 0) {
    const int saved = errno;
    ::unlink(tmpPath.c_str());
    std::fprintf(stderr, "gorilla-alloy: repack cache: rename failed for %s: %s\n", path.c_str(), std::strerror(saved));
    return false;
  }

  if (outBytesWritten) *outBytesWritten = totalFileSize;
  return true;
}

} // namespace q4e
