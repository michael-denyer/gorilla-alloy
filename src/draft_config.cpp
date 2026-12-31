#include "draft_config.hpp"

#include "json.hpp"

#include <fstream>
#include <stdexcept>

namespace q4e {

namespace {

bool readUint32Field(const JsonValue &v, uint32_t &out) {
  if (!v.isNumber() || !v.isInt || v.i64 < 0 || v.i64 > UINT32_MAX) return false;
  out = uint32_t(v.i64);
  return true;
}

bool readLayerArray(const JsonValue &v, uint32_t offset, uint32_t maxLayers, std::array<uint32_t, 5> &out) {
  if (!v.isArray() || v.arr.size() != 5) return false;
  for (size_t i = 0; i < 5; ++i) {
    uint32_t id = 0;
    if (!readUint32Field(v.arr[i], id)) return false;
    if (uint64_t(id) + offset >= maxLayers) throw std::runtime_error("draft config capture layer out of range");
    out[i] = id + offset;
  }
  return true;
}

} // namespace

DraftConfig loadDraftConfig(const std::string &safetensorsPath, uint32_t maxLayers, uint32_t vocabSize) {
  DraftConfig cfg;
  const size_t slash = safetensorsPath.find_last_of('/');
  const std::string cfgPath = (slash == std::string::npos ? "" : safetensorsPath.substr(0, slash + 1)) + "config.json";
  std::ifstream in(cfgPath);
  if (!in) return cfg;
  const JsonValue root = parseJson({std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()});
  if (!root.isObject()) throw std::runtime_error("draft config.json must be an object: " + cfgPath);

  if (const JsonValue *tlc = root.get("transformer_layer_config")) {
    if (const JsonValue *hd = tlc->get("head_dim"))
      if (!readUint32Field(*hd, cfg.headDim)) throw std::runtime_error("invalid draft head_dim in " + cfgPath);
  } else if (const JsonValue *hd = root.get("head_dim")) {
    if (!readUint32Field(*hd, cfg.headDim)) throw std::runtime_error("invalid draft head_dim in " + cfgPath);
  }
  if (cfg.headDim != 128u && cfg.headDim != 256u)
    throw std::runtime_error("unsupported draft head_dim (expected 128 or 256): " + std::to_string(cfg.headDim));

  if (const JsonValue *dc = root.get("dflash_config")) {
    if (const JsonValue *m = dc->get("mask_token_id"))
      if (!readUint32Field(*m, cfg.maskTokenId)) throw std::runtime_error("invalid mask_token_id in " + cfgPath);
  } else if (const JsonValue *m = root.get("mask_token_id")) {
    if (!readUint32Field(*m, cfg.maskTokenId)) throw std::runtime_error("invalid mask_token_id in " + cfgPath);
  }
  if (cfg.maskTokenId >= vocabSize)
    throw std::runtime_error("draft mask_token_id out of range: " + std::to_string(cfg.maskTokenId));

  if (const JsonValue *nc = root.get("sliding_window_non_causal")) {
    if (!nc->isBool()) throw std::runtime_error("invalid sliding_window_non_causal in " + cfgPath);
    cfg.nonCausalBlock = nc->b;
  }

  if (const JsonValue *aux = root.get("aux_hidden_state_layer_ids")) {
    if (!readLayerArray(*aux, 0u, maxLayers, cfg.captureLayers))
      throw std::runtime_error("invalid aux_hidden_state_layer_ids in " + cfgPath);
  } else if (const JsonValue *dc = root.get("dflash_config")) {
    if (const JsonValue *ids = dc->get("target_layer_ids"))
      if (!readLayerArray(*ids, 1u, maxLayers, cfg.captureLayers))
        throw std::runtime_error("invalid dflash_config.target_layer_ids in " + cfgPath);
  }
  return cfg;
}

} // namespace q4e
