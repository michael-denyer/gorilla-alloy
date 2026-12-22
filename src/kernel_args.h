// Argument structs shared by host and kernels.
#pragma once

#ifdef __METAL_VERSION__
typedef int i32;
typedef uint u32;
typedef ulong u64;
#else
#include <stdint.h>
typedef int32_t i32;
typedef uint32_t u32;
typedef uint64_t u64;
#endif

struct MatmulArgs {
  u32 K;           // elements per row
  u32 N;           // rows
  u64 rowBytes;    // bytes per row
  u32 batch;       // vectors (matmul)
  u32 xStride;     // floats between X vectors
  u32 yStride;     // floats between Y vectors
  u32 accumulate;  // Y += instead of Y =
  u32 round;       // round outputs to bf16
  u32 kSlices;     // mma: 128-value K slices per split, writing partial sums (0: no split)
  u32 splits;      // mma_reduce: partial sums to add
  u64 partStride;  // mma, mma_reduce: floats between splits' partial sums
};

// The MoE router's groups: expert e's slots are groups[257 + groups[e] .. 257 + groups[e + 1]);
// groups[kGroupActive] experts have slots, listed in order from groups[kGroupActive + 1].
#define kGroupActive (257 + 16 * 9)

// GDN tape row: raw qkv [8192] | k [16][128] | v [32][128] | decay [32] | beta [32].
#define kGdnTapeK 8192
#define kGdnTapeV (8192 + 2048)
#define kGdnTapeDecay (8192 + 2048 + 4096)
#define kGdnTapeBeta (kGdnTapeDecay + 32)
#define kGdnTapeStride (kGdnTapeBeta + 32)

// attn_decode_gqa8 takes a row's tokens kAttnSplit at a time, a threadgroup for
// each KV head, and attn_combine_f4 merges them. For dense context (p <= 2050) up to 33 splits
// cover 2112 tokens; sparse QSA attends <= 513 blocks (2052 tokens), also
// <= 33 splits at 16 blocks/split. kAttnMaxSplits sizes s.attnPart with headroom
// for smaller split sizes on long contexts / low row counts.
// A split's partials are its running max, sum and 256 unnormalized outputs.
#define kAttnSplit 64
#define kAttnMaxSplits 64
#define kAttnSplits kAttnMaxSplits
#define kAttnPart (2 + 256)

// QSA block-sparse attention indexer (docs/spec/gdn_attention.md §4).
#define kQsaBlock 4
#define kQsaTopBlocks 512
#define kQsaThreshold 2051
#define kQsaHeads 4
#define kQsaDim 128
#define kQsaPending 3
#define kQsaBlocksPerSplit 16
#define kQsaMaxSelected (kQsaTopBlocks + 1)

struct QsaArgs {
  u32 maxBlocks;
  u32 maskWords;
  u32 historyBlocks; // step.position / kQsaBlock
  u32 maxComplete;   // max over rows of (position + depth[r] + 1) / kQsaBlock
  u32 scoreStride;   // floats between rows in qsaScores
  u32 blocksPerSplit;
  u32 pad0;
  u32 pad1;
};

// A step's rows as a tree: row 0 follows the committed tokens and every other
// row's parent comes before it. path[r][d] is the row at depth d on row r's
// path, so path[r][depth[r]] == r. The previous step's committed rows are
// folded into the sequence state first (GDN state and conv, PLE history) or
// moved down to their positions (KV cache).
#define kTreeRows 16
struct StepTree {
  u32 rows;
  u32 position; // committed tokens before this step
  u32 fold;     // rows the previous step committed
  u32 pad;
  u32 depth[kTreeRows];
  u32 path[kTreeRows][kTreeRows];
  u32 folded[kTreeRows]; // the previous step's committed rows, its root first
};

struct QsaStepArgs {
  StepTree step;
  QsaArgs qa;
};

#ifdef __METAL_VERSION__
// Row r's token k back (k >= 1): a row of the step, or -n for the n-th latest committed token.
inline int tree_back(constant StepTree &step, uint r, uint k) {
  const uint d = step.depth[r];
  return k <= d ? int(step.path[r][d - k]) : -int(k - d);
}
#endif

struct HcNormArgs {
  u32 combine; // add branch * wPrev into the streams first
  u32 inject;  // compute injection weights
};

#define kPleNone 0xFFFFFFFFu

struct PleArgs {
  u64 mult[3];
  u32 offset[16];
  u32 vocab[16];
  u32 eos;
};

// DFlash2 draft (kernels/draft.metal).
struct RmsArgs {
  u32 width;
  float eps;
};

struct DraftConvArgs {
  u32 rows;
  u32 stage;    // 0 before the sublayer, 1 after it (adds the residual)
};

struct DraftHeadArgs {
  u32 rows;
  u32 heads;
  u32 stride;   // floats from a row to the next
  u32 position; // of row 0
};

struct DraftAttnArgs {
  u32 position; // of block row 0; the context holds positions below it
  u32 rows;
};

struct DraftRingArgs {
  u32 rows;
  u32 position; // of row 0
};

struct GatherArgs {
  u32 width;    // floats a row
  u32 rows[16]; // source row of each destination row
};

struct TopkArgs {
  u32 n;        // columns a row
  u32 split;    // columns from `split` on are tokens `split + offset` on
  u32 offset;
};

// The draft's matmul2d kernels (kernels/draft_m2d.metal).
struct DraftM2dArgs {
  u32 K;
  u32 N;
  u32 batch;
  u32 xStride;
  u32 yStride;
};

// The verify tree that draft_ahead_accept_embed walks.
struct DraftAheadTree {
  u32 rows;
  u32 oldPos;
  u32 vocab;
  u32 maxAccept;
  u32 tokens[16];
  i32 parents[16];
};

// Exact sampling (kernels/sampling.metal).
struct SampleArgs {
  u32 vocab;
  float temperature;
  float invTemp;
  float minLogitOffset; // T * log(minP), or -INFINITY when minP == 0
  float extractOffset;  // extract all tokens with z >= zMax + extractOffset
  u32 maxExtract;       // capacity of candidate buffer
  u32 row;              // row index in logits
  float u;              // uniform draw in [0, 1) for single-pass sampling
  u32 needSample;       // 1 to perform exact single-pass sample over the surviving set
};

// Metal 4 matmul2d(16, 32, 16) dense matmul args (kernels/dense_m2d.metal).
struct DenseM2dArgs {
  u32 K;
  u32 N;
  u32 rows;
  u32 xStride;
  u32 yStride;
  u32 accumulate;
  u32 round;
  u32 splits;
  u64 p1Off;
  u64 metaOff;
};

struct MultiM2dArgs {
  u32 K;
  u32 rows;
  u32 xStride;
  u32 pad;
  u32 N[3];
  u32 yStride[3];
  u32 round[3];
  u64 p1Off[3];
  u64 metaOff[3];
};
