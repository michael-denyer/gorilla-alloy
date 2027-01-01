#include "draft_config.hpp"

#include "json.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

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

std::string readConfigFile(const std::string &path, bool &notFound) {
  constexpr uint64_t kMaxDraftConfigBytes = 1024 * 1024;
  notFound = false;
  const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
  if (fd < 0) {
    const int err = errno;
    if (err == ENOENT) {
      struct stat lst {};
      if (::lstat(path.c_str(), &lst) == 0 && S_ISLNK(lst.st_mode))
        throw std::runtime_error("cannot open draft config " + path + ": dangling symlink");
      notFound = true;
      return {};
    }
    throw std::runtime_error("cannot open draft config " + path + ": " + std::strerror(err));
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 || uint64_t(st.st_size) > kMaxDraftConfigBytes) {
    ::close(fd);
    throw std::runtime_error("draft config.json must be a regular file <= 1 MiB: " + path);
  }
  std::string data;
  char buf[4096];
  for (;;) {
    const ssize_t n = ::read(fd, buf, sizeof buf);
    if (n > 0) {
      if (uint64_t(n) > kMaxDraftConfigBytes - data.size()) {
        ::close(fd);
        throw std::runtime_error("draft config.json exceeds 1 MiB: " + path);
      }
      data.append(buf, size_t(n));
    } else if (n == 0) {
      break;
    } else if (errno != EINTR) {
      const int err = errno;
      ::close(fd);
      throw std::runtime_error("cannot read draft config " + path + ": " + std::strerror(err));
    }
  }
  ::close(fd);
  return data;
}

void checkUintConst(const JsonValue *obj, const char *key, uint32_t expected, const std::string &cfgPath) {
  if (!obj) return;
  const JsonValue *v = obj->get(key);
  if (!v || v->isNull()) return;
  uint32_t got = 0;
  if (!readUint32Field(*v, got) || got != expected)
    throw std::runtime_error("unsupported draft " + std::string(key) + " (expected " + std::to_string(expected) +
                             ") in " + cfgPath);
}

void checkRopeTheta(const JsonValue *obj, const std::string &cfgPath) {
  if (!obj) return;
  const JsonValue *v = obj->get("rope_theta");
  if (!v || v->isNull()) return;
  const double got = v->isNumber() ? (v->isInt ? double(v->i64) : v->num) : -1.0;
  if (!v->isNumber() || got != 10000000.0)
    throw std::runtime_error("unsupported draft rope_theta (expected 10000000) in " + cfgPath);
}

} // namespace

std::string formatCaptureLayers(const std::array<uint32_t, 5> &layers) {
  std::string out;
  for (size_t i = 0; i < layers.size(); ++i) {
    if (i) out.push_back(',');
    out += std::to_string(layers[i]);
  }
  return out;
}

DraftConfig loadDraftConfig(const std::string &safetensorsPath, uint32_t maxLayers, uint32_t vocabSize) {
  DraftConfig cfg;
  const size_t slash = safetensorsPath.find_last_of('/');
  const std::string cfgPath = (slash == std::string::npos ? "" : safetensorsPath.substr(0, slash + 1)) + "config.json";
  bool notFound = false;
  const std::string body = readConfigFile(cfgPath, notFound);
  if (notFound) return cfg;
  const JsonValue root = parseJson(body);
  if (!root.isObject()) throw std::runtime_error("draft config.json must be an object: " + cfgPath);

  const JsonValue *tlc = root.get("transformer_layer_config");
  if (tlc && tlc->isNull()) tlc = nullptr;
  if (tlc && !tlc->isObject()) throw std::runtime_error("draft transformer_layer_config must be an object: " + cfgPath);
  const JsonValue *dc = root.get("dflash_config");
  if (dc && dc->isNull()) dc = nullptr;
  if (dc && !dc->isObject()) throw std::runtime_error("draft dflash_config must be an object: " + cfgPath);

  const JsonValue *hd = dc ? dc->get("head_dim") : nullptr;
  if (hd && hd->isNull()) hd = nullptr;
  if (!hd && tlc) hd = tlc->get("head_dim");
  if (hd && hd->isNull()) hd = nullptr;
  if (!hd) hd = root.get("head_dim");
  if (hd && !hd->isNull() && !readUint32Field(*hd, cfg.headDim))
    throw std::runtime_error("invalid draft head_dim in " + cfgPath);
  if (cfg.headDim != 128u && cfg.headDim != 256u)
    throw std::runtime_error("unsupported draft head_dim (expected 128 or 256): " + std::to_string(cfg.headDim));

  const JsonValue *maskVal = dc ? dc->get("mask_token_id") : nullptr;
  if (maskVal && maskVal->isNull()) maskVal = nullptr;
  if (!maskVal) maskVal = root.get("mask_token_id");
  if (maskVal && !maskVal->isNull() && !readUint32Field(*maskVal, cfg.maskTokenId))
    throw std::runtime_error("invalid mask_token_id in " + cfgPath);
  if (cfg.maskTokenId >= vocabSize)
    throw std::runtime_error("draft mask_token_id out of range: " + std::to_string(cfg.maskTokenId));

  // vLLM Speculators configs default sliding_window_non_causal to true when omitted.
  if (const JsonValue *smt = root.get("speculators_model_type"); smt && !smt->isNull()) cfg.nonCausalBlock = true;

  bool hasCausal = false;
  bool explicitNonCausal = false;
  const auto applyCausal = [&](bool nonCausal, const char *field) {
    if (hasCausal && explicitNonCausal != nonCausal)
      throw std::runtime_error(std::string("conflicting causality field ") + field + " in " + cfgPath);
    hasCausal = true;
    explicitNonCausal = nonCausal;
    cfg.nonCausalBlock = nonCausal;
  };
  if (const JsonValue *nc = root.get("sliding_window_non_causal"); nc && !nc->isNull()) {
    if (!nc->isBool()) throw std::runtime_error("invalid sliding_window_non_causal in " + cfgPath);
    applyCausal(nc->b, "sliding_window_non_causal");
  }
  if (const JsonValue *ic = root.get("is_causal"); ic && !ic->isNull()) {
    if (!ic->isBool()) throw std::runtime_error("invalid is_causal in " + cfgPath);
    applyCausal(!ic->b, "is_causal");
  }
  if (const JsonValue *dcCausal = dc ? dc->get("causal") : nullptr; dcCausal && !dcCausal->isNull()) {
    if (!dcCausal->isBool()) throw std::runtime_error("invalid dflash_config.causal in " + cfgPath);
    applyCausal(!dcCausal->b, "dflash_config.causal");
  }

  checkUintConst(&root, "num_hidden_layers", 5u, cfgPath);
  checkUintConst(tlc, "num_hidden_layers", 5u, cfgPath);
  checkUintConst(&root, "hidden_size", 2048u, cfgPath);
  checkUintConst(tlc, "hidden_size", 2048u, cfgPath);
  checkUintConst(&root, "intermediate_size", 6144u, cfgPath);
  checkUintConst(tlc, "intermediate_size", 6144u, cfgPath);
  checkUintConst(&root, "num_attention_heads", 16u, cfgPath);
  checkUintConst(tlc, "num_attention_heads", 16u, cfgPath);
  checkUintConst(&root, "num_key_value_heads", 2u, cfgPath);
  checkUintConst(tlc, "num_key_value_heads", 2u, cfgPath);
  checkUintConst(&root, "block_size", 8u, cfgPath);
  checkUintConst(dc, "block_size", 8u, cfgPath);
  checkUintConst(tlc, "block_size", 8u, cfgPath);
  checkUintConst(&root, "sliding_window", 2048u, cfgPath);
  checkUintConst(dc, "sliding_window", 2048u, cfgPath);
  checkUintConst(tlc, "sliding_window", 2048u, cfgPath);
  checkRopeTheta(&root, cfgPath);
  checkRopeTheta(dc, cfgPath);
  checkRopeTheta(root.get("rope_parameters"), cfgPath);
  checkRopeTheta(root.get("rope_scaling"), cfgPath);
  checkRopeTheta(tlc, cfgPath);
  if (tlc) {
    checkRopeTheta(tlc->get("rope_parameters"), cfgPath);
    checkRopeTheta(tlc->get("rope_scaling"), cfgPath);
  }

  const JsonValue *aux = root.get("aux_hidden_state_layer_ids");
  if (aux && aux->isNull()) aux = nullptr;
  const JsonValue *ids = dc ? dc->get("target_layer_ids") : nullptr;
  if (ids && ids->isNull()) ids = nullptr;
  std::array<uint32_t, 5> auxLayers{}, dcLayers{};
  if (aux && !readLayerArray(*aux, 0u, maxLayers, auxLayers))
    throw std::runtime_error("invalid aux_hidden_state_layer_ids in " + cfgPath);
  if (ids && !readLayerArray(*ids, 1u, maxLayers, dcLayers))
    throw std::runtime_error("invalid dflash_config.target_layer_ids in " + cfgPath);
  if (aux && ids && auxLayers != dcLayers)
    throw std::runtime_error("conflicting aux_hidden_state_layer_ids and target_layer_ids in " + cfgPath);
  if (aux) cfg.captureLayers = auxLayers;
  else if (ids) cfg.captureLayers = dcLayers;
  return cfg;
}

} // namespace q4e
