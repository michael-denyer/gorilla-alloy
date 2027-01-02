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
};

// Chained MoE router + indirect tile table layout in s.groups (kernels/moe_m2d.metal).
// Up to 128 routed slots (16 rows * 8 picks) + 1 shared expert = 129 active tiles.
#define kM2dTileRows 64u
#define kM2dGuCols 16u
#define kM2dDownCols 32u
#define kM2dChainedGridOff 0u
#define kM2dNTilesIdx 4u
#define kM2dTilesOff 16u
#define kM2dSlotsOff 416u
#define kM2dCountersOff 576u
#define kM2dSharedExpert 256u
#define kM2dGroupsWords (kM2dCountersOff + 129u * (1u + kM2dDownCols))

// Interleaved Q8_0 hyper-connection injection layout: char4[2048][4] (32768 B) | half4[256] scales (2048 B).
#define kHcInjectQ8OffScales 32768u

// The routed experts' IQ3 grids in one RGBA16Float texture, four values a texel, kIqGridWidth texels a row.
#define kIqGridWidth 64
#define kIqGridIq3S 0
#define kIqGridIq3Xxs 512
#define kIqGridTexels 768
// Packed IQ2_S/IQ2_XS grids in one RGBA32Uint texture: eight half values (one entry) per texel.
#define kIqGrid2Iq2S 0
#define kIqGrid2Iq2Xs 1024
#define kIqGrid2Texels 1536

// Bytes of a GDN step tape for 16 rows; gdn_fused.metal has its layout.
#define kGdnTapeBytes 461824

// attn_decode_gqa8 takes a row's tokens kAttnSplit at a time, a threadgroup for
// each KV head, and attn_combine_f4 merges them. For dense context (p <= 2050) up to 33 splits
// cover 2112 tokens; sparse QSA attends <= 513 blocks (2052 tokens), <= 9 splits
// of kQsaBlocksPerSplit. kAttnMaxSplits sizes s.attnPart with headroom.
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
#define kQsaBlocksPerSplit 64
#define kQsaMaxSelected (kQsaTopBlocks + 1)

struct QsaArgs {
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

// A row's PLE entries: 16 heads of 128 values, in blocks of 32 values and kPleBlockBytes.
#define kPleBlocks 64
#define kPleBlockBytes 18

// Split count for non-causal HD=256 draft attention (kernels/draft_m2d.metal, src/draft.mm).
#define kDraftAttnSplits 10u

// DFlash2 draft (kernels/draft_m2d.metal).
struct RmsArgs {
  u32 width;
  float eps;
};

struct DraftConvArgs {
  u32 rows;
  u32 stage;    // 0 before the sublayer, 1 after it (adds the residual)
};

struct TopkArgs {
  u32 n;        // columns a row
  u32 split;    // columns from `split` on are tokens `split + offset` on
  u32 offset;
};

struct DraftM2dArgs {
  u32 K;
  u32 N;
  u32 batch;
  u32 xStride;
  u32 yStride;
};

// Where a pass of the draft starts: the captures that join the context first, and the token to propose after.
// The host fills it in when it knows the accepted rows, draft_accept when the GPU finds them.
struct DraftStart {
  u32 anchor;   // follows the last of the captures
  u32 rows;     // captures to add
  u32 position; // of the first of them
  u32 path[16]; // their rows in the capture buffer
};

// A verify tree, for draft_accept.
struct DraftAcceptArgs {
  u32 rows;
  u32 most;     // rows to accept at most
  u32 position; // of row 0
  u32 vocab;
  u32 tokens[16];
  i32 parents[16];
};

// <|endoftext|> or <|im_end|>.
#define kStopTokenEndOfText 248044u
#define kStopTokenImEnd 248046u
inline bool isStopToken(u32 token) { return token == kStopTokenEndOfText || token == kStopTokenImEnd; }

// The longest path of a verify tree along which each row holds the target's own next token and no stop token, at
// most `most` rows. next[r] is the target's token after row r. Fills in `path` and returns its length. At
// temperature 0, the host finds the rows that a reply takes with it, and draft_accept those the draft goes on from.
template <class Tokens, class Parents, class Next, class Path>
inline u32 acceptedPath(u32 rows, u32 most, Tokens tokens, Parents parents, Next next, Path path) {
  u32 n = 1, row = 0;
  path[0] = 0;
  for (u32 r = 1; r < rows && n < most; ++r) // a row's children come after it
    if (parents[r] == i32(row) && tokens[r] == next[row] && !isStopToken(tokens[r])) path[n++] = row = r;
  return n;
}

// Exact sampling (kernels/sampling.metal).
#define kSampleSplits 8u

struct SampleArgs {
  u32 vocab;
  float temperature;
  float invTemp;
  float minLogitOffset; // T * log(minP), or -INFINITY when minP == 0
  float extractOffset;  // extract all tokens with z >= zMax + extractOffset
  u32 maxExtract;       // capacity of candidate buffer per row
  u32 row0;             // first row index in logits
  u32 needSample;       // 1 to perform single-pass sample over the surviving set
  u32 writeArgmax;      // 1 to write sampled token id into outTokens[r]
  float u[kTreeRows];   // uniform draws in [0, 1) for rows 0..rows-1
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

// What the screened output head knows of a tile of 32 tokens for one row, and the best logit of a rescored one.
struct HeadBound {
  float best;  // the highest logit by the codes' upper 4 bits alone
  float bound; // no logit of the tile is above it
};

struct HeadScore {
  float logit;
  u32 token;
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
