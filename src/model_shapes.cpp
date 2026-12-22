#include "model_shapes.hpp"

#include "gguf.hpp"

#include <stdexcept>

namespace q4e {

void requireModelShapes(const GgufModel &model) {
  constexpr uint64_t kVocab = 248320, kPleRows = 160003584;
  // For a tensor whose bytes a kernel reads from the file, the type counts too.
  auto raw = [&](const std::string &name, const std::vector<uint64_t> &dims, GgmlType type) {
    const Tensor &t = model.tensor(name, dims);
    if (t.type != type) throw std::runtime_error(name + " has the type " + typeName(t.type) + ", not " + typeName(type));
  };
  raw("token_embd.weight", {2048, kVocab}, GgmlType::BF16);
  raw("per_layer_token_embd.weight", {128, kPleRows}, GgmlType::IQ4_NL);
  model.tensor("output.weight", {2048, kVocab});
  model.tensor("output_hc_norm.weight", {8192});
  model.tensor("output_hc_down.weight", {8192, 256});
  model.tensor("output_hc_up.weight", {256, 8192});

  for (uint32_t L = 0; L < 40; ++L) {
    const std::string b = "blk." + std::to_string(L) + ".";
    for (const std::string &hc : {b + "hc_attn", b + "hc_ffn"}) {
      model.tensor(hc + "_norm.weight", {8192});
      model.tensor(hc + "_down_inject.weight", {8192, 260});
      model.tensor(hc + "_up.weight", {256, 8192});
    }
    if ((L + 1) % 4 == 0) {
      model.tensor(b + "attn_q.weight", {2048, 8192});
      model.tensor(b + "attn_k.weight", {2048, 512});
      model.tensor(b + "attn_v.weight", {2048, 512});
      model.tensor(b + "attn_output.weight", {4096, 2048});
      model.tensor(b + "attn_q_norm.weight", {256});
      model.tensor(b + "attn_k_norm.weight", {256});
      raw(b + "indexer.q_proj.weight", {2048, 512}, GgmlType::BF16);
      raw(b + "indexer.k_proj.weight", {2048, 128}, GgmlType::BF16);
      model.tensor(b + "indexer.q_norm.weight", {128});
      model.tensor(b + "indexer.k_norm.weight", {128});
    } else {
      model.tensor(b + "attn_qkv_gate.weight", {2048, 12288});
      model.tensor(b + "ssm_beta_alpha.weight", {2048, 64});
      model.tensor(b + "ssm_out.weight", {4096, 2048});
      model.tensor(b + "ssm_a", {32});
      model.tensor(b + "ssm_dt.bias", {32});
      model.tensor(b + "ssm_norm.weight", {128});
      model.tensor(b + "ssm_conv1d.weight", {4, 8192});
    }
    model.tensor(b + "ffn_gate_inp.weight", {2048, 256});
    model.tensor(b + "ffn_gate_inp_shexp.weight", {2048});
    model.tensor(b + "ffn_gate_exps.weight", {2048, 512, 256});
    model.tensor(b + "ffn_up_exps.weight", {2048, 512, 256});
    model.tensor(b + "ffn_down_exps.weight", {512, 2048, 256});
    model.tensor(b + "ffn_gate_shexp.weight", {2048, 512});
    model.tensor(b + "ffn_up_shexp.weight", {2048, 512});
    model.tensor(b + "ffn_down_shexp.weight", {512, 2048});
  }
  model.tensor("blk.1.ple_key.weight", {2048, 8192});
  model.tensor("blk.1.ple_value.weight", {2048, 2048});
  model.tensor("blk.1.ple_norm_key.weight", {8192});
  model.tensor("blk.1.ple_norm_query.weight", {8192});
  model.tensor("blk.1.ple_norm_conv.weight", {8192});
  model.tensor("blk.1.ple_conv1d.weight", {4, 8192});

  // PLE head h reads the sizes[h] rows from offsets[h] on.
  const auto offsets = model.metaUs("qwen4exp.ple.head_offsets"), sizes = model.metaUs("qwen4exp.ple.head_vocab_sizes");
  if (offsets.size() != 16 || sizes.size() != 16) throw std::runtime_error("unexpected PLE hash metadata");
  for (uint32_t h = 0; h < 16; ++h)
    if (!sizes[h] || sizes[h] > kPleRows || offsets[h] > kPleRows - sizes[h])
      throw std::runtime_error("PLE head " + std::to_string(h) + " is not inside per_layer_token_embd.weight");
}

} // namespace q4e
