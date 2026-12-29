// Argument structs shared by src/prefill.{hpp,mm} and kernels/prefill_*.metal.
#pragma once

#ifdef __METAL_VERSION__
typedef uint u32;
typedef ulong u64;
#else
#include <stdint.h>
typedef uint32_t u32;
typedef uint64_t u64;
#endif

// Max rows processed in one prefill chunk (aligned to 64).
#define kPrefillMaxChunk 2048u
// Sub-chunk size for barrier-free chunked WY GDN recurrence (matches matmul2d(16, 32, 16)).
#define kPrefillGdnBlock 16u
// Max expert tiles emitted for one chunk of up to 2048 rows with TILE_M = 32: 16384/32 + 256 = 768.
#define kPrefillMaxExpTiles 768u
#define kPrefillMoeTileM 32u
// For chunks up to this many rows, keep all routed MoE tiles in r16 to avoid sparse r32 waves.
#define kPrefillMoeForceR16MaxRows 256u

// Bytes per (block, value_head) GDNBlockSolution struct (aligned to 16 bytes).
#define kPrefillGdnSolBytes 2256u

struct PrefillDenseArgs {
  u32 K;
  u32 N;
  u32 rows;
  u32 xStride;
  u32 yStride;
  u32 kSplit; // K-split count for prefill_hc_down_n256_ks; 0 otherwise
};

struct PrefillI8QuantArgs {
  u32 K;
  u32 rows;
  u32 xStride;
  u32 storageRows;
};

struct PrefillI8DenseArgs {
  u32 K;
  u32 N;
  u32 rows;
  u32 storageRows;
  u32 yStride;
  u32 pad;
};

struct PrefillMultiDenseArgs {
  u32 K;
  u32 rows;
  u32 xStride;
  u32 pad;
  u32 N[3];
  u32 yStride[3];
  u32 pad2;
};

struct PrefillGdnArgs {
  u32 rows;
  u32 nBlocks;   // ceil(rows / kPrefillGdnBlock)
  u32 copyConv;  // 1 if writing carried convOut
  u32 pad;
};

// Max blocks in one 4-row sparse attention union list: 4 * 512 + 1 = 2049, rounded up to 2080.
#define kPrefillSparseListStride 2080u

struct PrefillAttnArgs {
  u32 pos0;      // committed tokens before this chunk
  u32 rows;      // rows in this chunk
  u32 maxRows;   // for mixed dense/sparse chunks: causal stops at min(rows, maxRows)
  u32 sparse0;   // first local row >= kQsaThreshold (rows when all dense)
  u32 firstGrp;  // first absolute 4-row sparse group: (pos0 + sparse0) >> 2
  u32 nGrps;     // number of absolute 4-row sparse groups covering [pos0+sparse0, pos0+rows)
  u32 maxComplete; // (pos0 + rows) / 4
  u32 maskWords;   // uint32 words per row in qsaMasks
};

struct PrefillQsaArgs {
  u32 pos0;        // committed tokens before this chunk
  u32 rows;        // rows in this chunk
  u32 firstBlk;    // first block completed inside this chunk: (pos0 + 3) / 4
  u32 nNewBlks;    // blocks completed inside this chunk
  u32 maxComplete; // (pos0 + rows) / 4
  u32 scoreStride; // floats between rows in qsaScores (aligned to 64)
  u32 needQ;       // 1 if chunk has any row >= kQsaThreshold
  u32 maskWords;   // uint32 words per row in qsaMasks
};

struct PrefillPleArgs {
  u64 mult[3];
  u32 offset[16];
  u32 vocab[16];
  u32 eos;
  u32 pos0;
  u32 rows;
  u32 pad;
};

struct PrefillHcArgs {
  u32 rows;
  u32 combine;
  u32 inject;
  u32 pad;
};

// Indirect dispatch header at start of expTileBuf:
//   [0..2]:   MTLDispatchThreadgroupsIndirectArguments for gate+up r16 (16, n16, 1)
//   [3..5]:   MTLDispatchThreadgroupsIndirectArguments for down r16    (32, n16, 1)
//   [6]:      totalTiles (n16 + n32)
//   [7]:      n16 (index of first r32 tile; 0 in tests that omit r16/r32 split)
//   [8..]:    tile meta triples (expert, start, count), 3 uints per tile ([0..n16) then [n16..total))
//   [kPrefillTileR32Args..+5]: indirect args for gu r32 and down r32
#define kPrefillTileHeader 8u
#define kPrefillTileDownX 3u
#define kPrefillTileCount 6u
#define kPrefillTileR16Count 7u
#define kPrefillTileR32Args (kPrefillTileHeader + kPrefillMaxExpTiles * 3u)
#define kPrefillTileBufWords (kPrefillTileR32Args + 8u)
