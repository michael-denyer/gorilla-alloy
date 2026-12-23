VERSION := 0.2.0
# The minimum macOS a build declares. Never go below 26.2: the kernels rely on the cooperative
# tensor layout Apple uses from there, and a 26.0 library fails the start-up check in src/layout_check.mm.
export MACOSX_DEPLOYMENT_TARGET := 27.3
PREFIX ?= /usr/local
DIST := dist
CXX := clang++
WERROR ?=
CXXFLAGS := -std=c++20 -O2 -g -Wall -Wextra -Wno-unused-parameter $(WERROR) -DGORILLA_ALLOY_VERSION=\"$(VERSION)\"
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc
FRAMEWORKS := -framework Metal -framework Foundation -framework IOSurface
BUILD := build
CPP_SRC := src/gguf.cpp src/model_shapes.cpp src/tokenizer.cpp src/dequant.cpp src/safetensors.cpp src/reference.cpp src/draft_ref.cpp src/lookup.cpp src/sampling_cpu.cpp
MM_SRC := src/gpu.mm src/ane.mm src/repack_cache.mm src/engine.mm src/layout_check.mm src/encoder.mm src/forward.mm src/draft.mm src/sampling.mm src/speculate.mm src/bench.mm src/prefill.mm
SERVER_SRC := src/json.cpp src/http.cpp src/chat.mm src/session.mm src/server.mm
KERNELS := $(wildcard kernels/*.metal)
KERNEL_HEADERS := $(wildcard kernels/*.h) src/quant_tables.h src/types.h src/kernel_args.h
# src/*.h are shared with the kernels (kernel_args.h's structs), so host binaries depend on them too.
HOST_HEADERS := $(wildcard src/*.hpp src/*.h)
AIR := $(patsubst kernels/%.metal,$(BUILD)/%.air,$(KERNELS))
GGUF := $(HOME)/.cache/huggingface/hub/models--oracomputing--Qwen4-35B-A3B-Ora-GGUF/snapshots/9ec7eff2ded6ad0ed4b62ed43c0de63f1065e07b/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf
DRAFT := $(HOME)/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/c5a9152602aa9af9165e518f1df3aa09688217fe/model.safetensors

.PHONY: all test test-full install dmg release-tarball clean
all: $(BUILD)/gorilla-alloy $(BUILD)/gorilla-alloy.metallib

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.air: kernels/%.metal $(KERNEL_HEADERS) | $(BUILD)
	xcrun metal -std=metal4.0 -O2 $(WERROR) -c $< -o $@

$(BUILD)/gorilla-alloy.metallib: $(AIR)
	xcrun metallib $^ -o $@

# The kernels of the start-up checks built for macOS 26.0, whose tensor layout they do not match.
$(BUILD)/macos26/%.air: kernels/%.metal $(KERNEL_HEADERS)
	mkdir -p $(BUILD)/macos26
	MACOSX_DEPLOYMENT_TARGET=26.0 xcrun metal -std=metal4.0 -O2 -c $< -o $@

CHECKED_KERNELS := dense_m2d moe_m2d draft_m2d prefill_moe prefill_attn prefill_dense
$(BUILD)/macos26/gorilla-alloy.metallib: $(CHECKED_KERNELS:%=$(BUILD)/macos26/%.air)
	MACOSX_DEPLOYMENT_TARGET=26.0 xcrun metallib $^ -o $@

$(BUILD)/gorilla-alloy: src/main.mm $(CPP_SRC) $(MM_SRC) $(SERVER_SRC) $(HOST_HEADERS) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $(FRAMEWORKS) -o $@ src/main.mm $(CPP_SRC) $(MM_SRC) $(SERVER_SRC)

$(BUILD)/tok_test: tools/tok_test.cpp $(CPP_SRC) | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $^

$(BUILD)/dequant_test: tools/dequant_test.cpp src/gguf.cpp src/dequant.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $^

MATMUL_TEST_SRC := tools/matmul_test.mm src/gpu.mm src/gguf.cpp src/dequant.cpp
$(BUILD)/matmul_test: $(MATMUL_TEST_SRC) $(HOST_HEADERS) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $(FRAMEWORKS) -o $@ $(MATMUL_TEST_SRC)

LAYOUT_TEST_SRC := tools/layout_test.mm $(CPP_SRC) src/gpu.mm src/repack_cache.mm src/engine.mm src/layout_check.mm src/encoder.mm src/forward.mm src/draft.mm
$(BUILD)/layout_test: $(LAYOUT_TEST_SRC) $(HOST_HEADERS) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $(FRAMEWORKS) -o $@ $(LAYOUT_TEST_SRC)

DRAFT_CHECK_SRC := tools/draft_check.mm $(CPP_SRC) src/gpu.mm src/repack_cache.mm src/engine.mm src/layout_check.mm src/encoder.mm src/forward.mm src/draft.mm
$(BUILD)/draft_check: $(DRAFT_CHECK_SRC) $(HOST_HEADERS) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $(FRAMEWORKS) -o $@ $(DRAFT_CHECK_SRC)

MATMUL_BENCH_SRC := tools/matmul_bench.mm src/gguf.cpp src/gpu.mm
$(BUILD)/matmul_bench: $(MATMUL_BENCH_SRC) $(HOST_HEADERS) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $(FRAMEWORKS) -o $@ $(MATMUL_BENCH_SRC)

PINNED_CHECK_SRC :=tools/pinned_check.mm $(CPP_SRC) src/gpu.mm src/repack_cache.mm src/engine.mm src/layout_check.mm src/encoder.mm src/forward.mm
$(BUILD)/pinned_check: $(PINNED_CHECK_SRC) $(HOST_HEADERS) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $(FRAMEWORKS) -o $@ $(PINNED_CHECK_SRC)

STEP_PROFILE_SRC :=tools/step_profile.mm $(CPP_SRC) src/gpu.mm src/repack_cache.mm src/engine.mm src/layout_check.mm src/encoder.mm src/forward.mm
$(BUILD)/step_profile: $(STEP_PROFILE_SRC) $(HOST_HEADERS) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $(FRAMEWORKS) -o $@ $(STEP_PROFILE_SRC)

GREEDY_TRACE_SRC := tools/greedy_trace.mm $(CPP_SRC) src/gpu.mm src/repack_cache.mm src/engine.mm src/layout_check.mm src/encoder.mm src/forward.mm
$(BUILD)/greedy_trace: $(GREEDY_TRACE_SRC) $(HOST_HEADERS) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $(FRAMEWORKS) -o $@ $(GREEDY_TRACE_SRC)

LAYER_CHECK_SRC := tools/layer_check.mm $(CPP_SRC) src/gpu.mm src/repack_cache.mm src/engine.mm src/layout_check.mm src/encoder.mm src/forward.mm
$(BUILD)/layer_check: $(LAYER_CHECK_SRC) $(HOST_HEADERS) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $(FRAMEWORKS) -o $@ $(LAYER_CHECK_SRC)

PREFILL_CHECK_SRC := tools/prefill_check.mm $(CPP_SRC) src/gpu.mm src/repack_cache.mm src/engine.mm src/layout_check.mm src/encoder.mm src/forward.mm src/prefill.mm
$(BUILD)/prefill_check: $(PREFILL_CHECK_SRC) $(HOST_HEADERS) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $(FRAMEWORKS) -o $@ $(PREFILL_CHECK_SRC)

CACHE_TEST_SRC := tools/cache_test.mm $(CPP_SRC) src/gpu.mm src/repack_cache.mm src/engine.mm src/layout_check.mm src/encoder.mm src/forward.mm
$(BUILD)/cache_test: $(CACHE_TEST_SRC) $(HOST_HEADERS) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $(FRAMEWORKS) -o $@ $(CACHE_TEST_SRC)

$(BUILD)/ane_test: tools/ane_test.mm src/ane.mm | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $(FRAMEWORKS) -o $@ $^

test: $(BUILD)/tok_test $(BUILD)/lookup_test $(BUILD)/parser_test $(BUILD)/server_proto_test $(BUILD)/sampling_prop_test $(BUILD)/dequant_prop_test $(BUILD)/dequant_test $(BUILD)/matmul_test $(BUILD)/matmul_bench $(BUILD)/ane_test $(BUILD)/layout_test $(BUILD)/prefill_check $(BUILD)/draft_check $(BUILD)/sample_check $(BUILD)/gorilla-alloy $(BUILD)/gorilla-alloy.metallib $(BUILD)/macos26/gorilla-alloy.metallib
	@printf 'Hello, world!\0<|im_start|>user\n2 + 2 = 4\n<|im_end|>\0日本語テスト 🚀' > $(BUILD)/tok_smoke.in
	@printf '9419 11 1814 0\n248045 846 198 17 478 220 17 283 220 19 198 248046\n247359 181801 10838 248 222\n' > $(BUILD)/tok_smoke.exp
	@(printf '\0'; printf 'banana%.0s' $$(seq 7000)) >> $(BUILD)/tok_smoke.in
	@(printf '6636 276'; printf ' 365 27683%.0s' $$(seq 6998); printf ' 36903 3253\n') >> $(BUILD)/tok_smoke.exp
	ulimit -t 5; $(BUILD)/tok_test $(GGUF) $(BUILD)/tok_smoke.in > $(BUILD)/tok_smoke.out
	diff -u $(BUILD)/tok_smoke.exp $(BUILD)/tok_smoke.out
	$(BUILD)/lookup_test
	$(BUILD)/parser_test
	$(BUILD)/server_proto_test
	$(BUILD)/sampling_prop_test
	$(BUILD)/dequant_prop_test
	python3 tools/cli_test.py $(BUILD)/gorilla-alloy
	! GORILLA_ALLOY_METALLIB=$(BUILD)/macos26/gorilla-alloy.metallib $(BUILD)/gorilla-alloy --model $(GGUF) --no-cache greedy hi 1 2> $(BUILD)/macos26.err
	grep 'wrong matrix products' $(BUILD)/macos26.err
	$(BUILD)/layout_test $(BUILD)/gorilla-alloy.metallib $(BUILD)/macos26/gorilla-alloy.metallib
	$(BUILD)/dequant_test $(GGUF)
	$(BUILD)/matmul_test $(GGUF) $(BUILD)/gorilla-alloy.metallib
	for t in 13 14; do $(BUILD)/matmul_bench $(GGUF) $(BUILD)/gorilla-alloy.metallib decodediff:$$t || exit 1; done
	$(BUILD)/ane_test 8 2048 6144
	$(BUILD)/prefill_check $(GGUF) $(BUILD)/gorilla-alloy.metallib LICENSE --chunk 64 --max-tok 128
	$(BUILD)/draft_check $(GGUF) $(BUILD)/gorilla-alloy.metallib $(DRAFT)
	$(BUILD)/sample_check $(GGUF) $(BUILD)/gorilla-alloy.metallib $(DRAFT) --n 2

# A layer_check of one layer copies only that layer's weights (about 2 GB), so four run at once.
test-full: all test $(BUILD)/layer_check $(BUILD)/pinned_check $(BUILD)/cache_test $(BUILD)/fault_inject.dylib
	for l in $$(seq 0 39); do $(BUILD)/layer_check $(GGUF) $(BUILD)/gorilla-alloy.metallib bits:$$l || exit 1; done
	seq 0 39 | xargs -P 4 -n 1 sh -c '$(BUILD)/layer_check $(GGUF) $(BUILD)/gorilla-alloy.metallib $$0 > $(BUILD)/layer_check_$$0.out || { cat $(BUILD)/layer_check_$$0.out; exit 1; }'
	$(BUILD)/layer_check $(GGUF) $(BUILD)/gorilla-alloy.metallib head
	$(BUILD)/pinned_check $(GGUF) $(BUILD)/gorilla-alloy.metallib LICENSE 30
	$(BUILD)/prefill_check $(GGUF) $(BUILD)/gorilla-alloy.metallib LICENSE --chunk 2048
	$(BUILD)/draft_check $(GGUF) $(BUILD)/gorilla-alloy.metallib $(DRAFT) --reference LICENSE
	$(BUILD)/sample_check $(GGUF) $(BUILD)/gorilla-alloy.metallib $(DRAFT) --n 10
	$(BUILD)/cache_test $(GGUF) $(BUILD)/gorilla-alloy.metallib
	python3 tools/server_test.py --bin $(BUILD)/gorilla-alloy --model $(GGUF) --draft $(DRAFT)

$(BUILD)/lookup_test: tools/lookup_test.cpp src/lookup.cpp src/lookup.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ tools/lookup_test.cpp src/lookup.cpp

$(BUILD)/parser_test: tools/parser_test.cpp src/gguf.cpp src/safetensors.cpp src/tokenizer.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $^

$(BUILD)/server_proto_test: tools/server_proto_test.cpp src/json.cpp src/http.cpp $(HOST_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ tools/server_proto_test.cpp src/json.cpp src/http.cpp

$(BUILD)/sampling_prop_test: tools/sampling_prop_test.cpp src/sampling_cpu.cpp src/sampling_cpu.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ tools/sampling_prop_test.cpp src/sampling_cpu.cpp

$(BUILD)/dequant_prop_test: tools/dequant_prop_test.cpp src/dequant.cpp src/gguf.cpp $(HOST_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ tools/dequant_prop_test.cpp src/dequant.cpp src/gguf.cpp

SAMPLE_CHECK_SRC := tools/sample_check.mm $(CPP_SRC) src/gpu.mm src/repack_cache.mm src/engine.mm src/layout_check.mm src/encoder.mm src/forward.mm src/draft.mm src/sampling.mm src/speculate.mm src/prefill.mm
$(BUILD)/sample_check: $(SAMPLE_CHECK_SRC) $(HOST_HEADERS) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $(FRAMEWORKS) -o $@ $(SAMPLE_CHECK_SRC)

$(BUILD)/fault_inject.dylib: tools/fault_inject.mm | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) -framework Metal -framework Foundation -dynamiclib -o $@ $<

install: all
	install -d "$(DESTDIR)$(PREFIX)/bin"
	install -d "$(DESTDIR)$(PREFIX)/share/gorilla-alloy"
	install -d "$(DESTDIR)$(PREFIX)/share/doc/gorilla-alloy"
	install -m 755 $(BUILD)/gorilla-alloy "$(DESTDIR)$(PREFIX)/bin/gorilla-alloy"
	install -m 644 $(BUILD)/gorilla-alloy.metallib "$(DESTDIR)$(PREFIX)/share/gorilla-alloy/gorilla-alloy.metallib"
	install -m 644 LICENSE THIRD_PARTY_NOTICES "$(DESTDIR)$(PREFIX)/share/doc/gorilla-alloy/"

release-tarball: all
	./packaging/build-tarball.sh "$(VERSION)"

dmg: all
	./packaging/build-dmg.sh "$(VERSION)"

clean:
	rm -rf $(BUILD) $(DIST)

# Fuzz targets for the code that reads model files and prompts; see fuzz/README.md. Apple's clang
# ships without libFuzzer, so on a Mac LIB_FUZZING_ENGINE names the runtime of another clang.
LIB_FUZZING_ENGINE ?= -fsanitize=fuzzer
FUZZ_SECONDS ?= 60
FUZZ_SMOKE_RUNS ?= 5000
FUZZ_DIR := $(BUILD)/fuzz
FUZZ_TARGETS := fuzz_gguf fuzz_safetensors fuzz_tokenizer fuzz_vocabulary fuzz_server
FUZZ_SRC := src/gguf.cpp src/safetensors.cpp src/tokenizer.cpp src/json.cpp src/http.cpp
FUZZ_FLAGS := $(CXXFLAGS) -O1 -fno-omit-frame-pointer -include fuzz/memory_file.hpp \
              -fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=all
.PHONY: fuzz fuzz-seeds fuzz-smoke $(FUZZ_TARGETS)

$(FUZZ_DIR)/%: fuzz/%.cpp $(wildcard fuzz/*.hpp) $(FUZZ_SRC) $(HOST_HEADERS) src/unicode_tables.inc
	mkdir -p $(FUZZ_DIR)
	$(CXX) $(FUZZ_FLAGS) -o $@ $< $(FUZZ_SRC) $(LIB_FUZZING_ENGINE)

$(FUZZ_DIR)/seeds: fuzz/make_seeds.py
	python3 fuzz/make_seeds.py $@
	touch $@

# Replays the valid seeds only, so it gives the same result on every run.
fuzz-seeds: $(FUZZ_TARGETS:%=$(FUZZ_DIR)/%) $(FUZZ_DIR)/seeds
	for t in $(FUZZ_TARGETS); do \
		$(FUZZ_DIR)/$$t -runs=0 -artifact_prefix=$(FUZZ_DIR)/failed-$$t- $(FUZZ_DIR)/seeds/$$t || exit 1; \
	done

# Short pass per target for pull requests. It repeats only without address randomization.
fuzz-smoke: $(FUZZ_TARGETS:%=$(FUZZ_DIR)/%) $(FUZZ_DIR)/seeds
	for t in $(FUZZ_TARGETS); do \
		rm -rf $(FUZZ_DIR)/smoke-$$t && mkdir -p $(FUZZ_DIR)/smoke-$$t; \
		$(FUZZ_DIR)/$$t -seed=1 -runs=$(FUZZ_SMOKE_RUNS) -timeout=10 -artifact_prefix=$(FUZZ_DIR)/failed-$$t- $(FUZZ_DIR)/smoke-$$t $(FUZZ_DIR)/seeds/$$t || exit 1; \
	done

$(FUZZ_TARGETS): %: $(FUZZ_DIR)/% $(FUZZ_DIR)/seeds
	mkdir -p $(FUZZ_DIR)/corpus/$@
	$(FUZZ_DIR)/$@ -max_total_time=$(FUZZ_SECONDS) -timeout=10 -artifact_prefix=$(FUZZ_DIR)/failed-$@- \
		$(FUZZ_DIR)/corpus/$@ $(FUZZ_DIR)/seeds/$@

fuzz: $(FUZZ_TARGETS)
