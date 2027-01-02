VERSION := 0.4.2
# The minimum macOS a build declares. Never go below 26.2: the kernels rely on the cooperative
# tensor layout Apple uses from there, and a 26.0 library fails the start-up check in src/layout_check.mm.
export MACOSX_DEPLOYMENT_TARGET := 27.3
PREFIX ?= /usr/local
DIST := dist
CXX := clang++
WERROR ?=
CXXFLAGS := -std=c++20 -O2 -g -Wall -Wextra -Wno-unused-parameter -fstack-protector-strong -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2 -Werror=format-security $(WERROR) -DGORILLA_ALLOY_VERSION=\"$(VERSION)\"
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc
FRAMEWORKS := -framework Metal -framework Foundation -framework IOSurface
BUILD := build
# Everything in src except main.mm is compiled once into this library, which every program links.
ENGINE := $(BUILD)/libgorilla-alloy.a
ENGINE_SRC := $(filter-out src/main.mm,$(wildcard src/*.cpp src/*.mm))
# The checks and benchmarks: one program per file.
TOOL_SRC := $(filter-out tools/fault_inject.mm,$(wildcard tools/*.cpp tools/*.mm))
TOOLS := $(patsubst tools/%,$(BUILD)/%,$(basename $(TOOL_SRC)))
KERNELS := $(wildcard kernels/*.metal)
KERNEL_HEADERS := $(wildcard kernels/*.h) src/quant_tables.h src/types.h src/kernel_args.h
AIR := $(patsubst kernels/%.metal,$(BUILD)/%.air,$(KERNELS))
GGUF := $(HOME)/.cache/huggingface/hub/models--oracomputing--Qwen4-35B-A3B-Ora-GGUF/snapshots/9ec7eff2ded6ad0ed4b62ed43c0de63f1065e07b/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf
DRAFT := $(HOME)/.cache/huggingface/hub/models--RedHatAI--Qwen4-35B-A3B-speculator.dflash2/snapshots/49ab9ca915c9e1feb7df30313b1c6b3fb42eba4a/model.safetensors
DRAFT_INCOAI := $(HOME)/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/c5a9152602aa9af9165e518f1df3aa09688217fe/model.safetensors

.PHONY: all tools check-invariants test test-full install dmg release-tarball clean
all: $(BUILD)/gorilla-alloy $(BUILD)/gorilla-alloy.metallib

tools: $(TOOLS)

check-invariants:
	python3 tools/check_repo_invariants.py
	python3 tools/invariants_test.py

$(BUILD) $(BUILD)/obj/src $(BUILD)/obj/tools:
	mkdir -p $@

$(BUILD)/%.air: kernels/%.metal $(KERNEL_HEADERS) Makefile | $(BUILD)
	xcrun metal -std=metal4.0 -O2 $(WERROR) -c $< -o $@

$(BUILD)/gorilla-alloy.metallib: $(AIR)
	xcrun metallib $^ -o $@

# The kernels of the start-up checks built for macOS 26.0, whose tensor layout they do not match.
$(BUILD)/macos26/%.air: kernels/%.metal $(KERNEL_HEADERS) Makefile
	mkdir -p $(BUILD)/macos26
	MACOSX_DEPLOYMENT_TARGET=26.0 xcrun metal -std=metal4.0 -O2 -c $< -o $@

CHECKED_KERNELS := dense_m2d moe_m2d draft_m2d prefill_moe prefill_attn prefill_dense prefill_hc
$(BUILD)/macos26/gorilla-alloy.metallib: $(CHECKED_KERNELS:%=$(BUILD)/macos26/%.air)
	MACOSX_DEPLOYMENT_TARGET=26.0 xcrun metallib $^ -o $@

# -MMD writes down which headers each file includes, for the next build.
$(BUILD)/obj/%.o: %.cpp Makefile | $(BUILD)/obj/src $(BUILD)/obj/tools
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/obj/%.o: %.mm Makefile | $(BUILD)/obj/src $(BUILD)/obj/tools
	$(CXX) $(OBJCXXFLAGS) -MMD -MP -c $< -o $@

-include $(wildcard $(BUILD)/obj/*/*.d)

# Deleting a source changes nothing but the folder's date, so the library depends on src as well.
$(ENGINE): $(patsubst %,$(BUILD)/obj/%.o,$(basename $(ENGINE_SRC))) src
	xcrun libtool -static -o $@ $(filter %.o,$^)

$(BUILD)/gorilla-alloy: $(BUILD)/obj/src/main.o $(ENGINE)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS) -o $@ $^

$(TOOLS): $(BUILD)/%: $(BUILD)/obj/tools/%.o $(ENGINE)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(FRAMEWORKS) -o $@ $^

test: $(BUILD)/tok_test $(BUILD)/lookup_test $(BUILD)/verify_tree_test $(BUILD)/parser_test $(BUILD)/server_proto_test $(BUILD)/sampling_prop_test $(BUILD)/dequant_prop_test $(BUILD)/dequant_test $(BUILD)/matmul_test $(BUILD)/matmul_bench $(BUILD)/moe_decode_test $(BUILD)/ane_test $(BUILD)/layout_test $(BUILD)/prefill_edge_test $(BUILD)/prefill_check $(BUILD)/draft_check $(BUILD)/sample_check $(BUILD)/gorilla-alloy $(BUILD)/gorilla-alloy.metallib $(BUILD)/macos26/gorilla-alloy.metallib
	@printf 'Hello, world!\0<|im_start|>user\n2 + 2 = 4\n<|im_end|>\0日本語テスト 🚀' > $(BUILD)/tok_smoke.in
	@printf '9419 11 1814 0\n248045 846 198 17 478 220 17 283 220 19 198 248046\n247359 181801 10838 248 222\n' > $(BUILD)/tok_smoke.exp
	@(printf '\0'; printf 'banana%.0s' $$(seq 7000)) >> $(BUILD)/tok_smoke.in
	@(printf '6636 276'; printf ' 365 27683%.0s' $$(seq 6998); printf ' 36903 3253\n') >> $(BUILD)/tok_smoke.exp
	ulimit -t 5; $(BUILD)/tok_test $(GGUF) $(BUILD)/tok_smoke.in > $(BUILD)/tok_smoke.out
	diff -u $(BUILD)/tok_smoke.exp $(BUILD)/tok_smoke.out
	$(BUILD)/lookup_test
	$(BUILD)/verify_tree_test
	$(BUILD)/parser_test
	$(BUILD)/server_proto_test
	$(BUILD)/sampling_prop_test
	$(BUILD)/dequant_prop_test
	python3 tools/cli_test.py $(BUILD)/gorilla-alloy
	python3 tools/draft_train/test_train_helpers.py
	python3 tools/check_repo_invariants.py
	python3 tools/invariants_test.py
	! GORILLA_ALLOY_METALLIB=$(BUILD)/macos26/gorilla-alloy.metallib $(BUILD)/gorilla-alloy --model $(GGUF) --no-cache greedy hi 1 2> $(BUILD)/macos26.err
	grep 'wrong matrix products' $(BUILD)/macos26.err
	$(BUILD)/layout_test $(BUILD)/gorilla-alloy.metallib $(BUILD)/macos26/gorilla-alloy.metallib
	$(BUILD)/dequant_test $(GGUF)
	$(BUILD)/matmul_test $(GGUF) $(BUILD)/gorilla-alloy.metallib
	$(BUILD)/moe_decode_test $(GGUF) $(BUILD)/gorilla-alloy.metallib
	$(BUILD)/prefill_edge_test $(BUILD)/gorilla-alloy.metallib
	for t in 13 14; do $(BUILD)/matmul_bench $(GGUF) $(BUILD)/gorilla-alloy.metallib decodediff:$$t || exit 1; done
	$(BUILD)/ane_test 8 2048 6144
	$(BUILD)/prefill_check $(GGUF) $(BUILD)/gorilla-alloy.metallib LICENSE --chunk 64 --max-tok 128
	$(BUILD)/draft_check $(GGUF) $(BUILD)/gorilla-alloy.metallib $(DRAFT)
	$(BUILD)/sample_check $(GGUF) $(BUILD)/gorilla-alloy.metallib $(DRAFT) --n 2

# A layer_check of one layer copies only that layer's weights (about 2 GB), so four run at once.
test-full: all test $(BUILD)/layer_check $(BUILD)/head_test $(BUILD)/pinned_check $(BUILD)/cache_test $(BUILD)/fault_inject.dylib
	for l in $$(seq 0 39); do $(BUILD)/layer_check $(GGUF) $(BUILD)/gorilla-alloy.metallib bits:$$l || exit 1; done
	LAYER_CHECK_LONG=2100 $(BUILD)/layer_check $(GGUF) $(BUILD)/gorilla-alloy.metallib bits:3
	seq 0 39 | xargs -P 4 -n 1 sh -c '$(BUILD)/layer_check $(GGUF) $(BUILD)/gorilla-alloy.metallib $$0 > $(BUILD)/layer_check_$$0.out || { cat $(BUILD)/layer_check_$$0.out; exit 1; }'
	$(BUILD)/layer_check $(GGUF) $(BUILD)/gorilla-alloy.metallib head
	$(BUILD)/head_test $(GGUF) $(BUILD)/gorilla-alloy.metallib LICENSE
	$(BUILD)/pinned_check $(GGUF) $(BUILD)/gorilla-alloy.metallib LICENSE 30
	$(BUILD)/prefill_check $(GGUF) $(BUILD)/gorilla-alloy.metallib LICENSE --chunk 2048
	$(BUILD)/draft_check $(GGUF) $(BUILD)/gorilla-alloy.metallib $(DRAFT) --reference LICENSE
	@if [ -f "$(DRAFT_INCOAI)" ]; then $(BUILD)/draft_check $(GGUF) $(BUILD)/gorilla-alloy.metallib $(DRAFT_INCOAI) --reference LICENSE; else echo "skipping incoai draft_check --reference (not cached)"; fi
	$(BUILD)/sample_check $(GGUF) $(BUILD)/gorilla-alloy.metallib $(DRAFT) --n 10
	$(BUILD)/cache_test $(GGUF) $(BUILD)/gorilla-alloy.metallib
	$(BUILD)/gorilla-alloy --model $(GGUF) --draft $(DRAFT) bench --rounds 1 --nonce-seed 42 --max-tokens 32 --out $(BUILD)/nonce_a.jsonl
	$(BUILD)/gorilla-alloy --model $(GGUF) --draft $(DRAFT) bench --rounds 1 --nonce-seed 42 --max-tokens 32 --out $(BUILD)/nonce_b.jsonl
	@python3 -c 'import json, sys; keys = ("category", "prompt_tokens", "completion_tokens", "finish_reason", "cycles", "draft_n", "draft_accepted"); a, b = [[{k: json.loads(l)[k] for k in keys} for l in open(p)] for p in sys.argv[1:3]]; sys.exit(f"nonce-seed determinism: FAIL\n{a}\n{b}") if len(a) != 6 or a != b else print("nonce-seed determinism: PASS (6/6 prompts)")' $(BUILD)/nonce_a.jsonl $(BUILD)/nonce_b.jsonl
	python3 tools/server_test.py --bin $(BUILD)/gorilla-alloy --model $(GGUF) --draft $(DRAFT)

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
FUZZ_TARGETS := fuzz_gguf fuzz_safetensors fuzz_draft_config fuzz_chat fuzz_tokenizer fuzz_vocabulary fuzz_server
FUZZ_SRC := src/gguf.cpp src/safetensors.cpp src/draft_config.cpp src/tokenizer.cpp src/json.cpp src/http.cpp src/sampling_cpu.cpp
FUZZ_FLAGS := $(CXXFLAGS) -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0 -O1 -fno-omit-frame-pointer -include fuzz/memory_file.hpp \
              -fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=all
.PHONY: fuzz fuzz-seeds fuzz-smoke $(FUZZ_TARGETS)

$(FUZZ_DIR)/fuzz_chat: fuzz/fuzz_chat.cpp $(wildcard fuzz/*.hpp) $(FUZZ_SRC) src/chat.mm src/chat_reply.cpp $(wildcard src/*.hpp src/*.h) src/unicode_tables.inc
	mkdir -p $(FUZZ_DIR)
	$(CXX) $(FUZZ_FLAGS) -o $@ $< $(FUZZ_SRC) src/chat_reply.cpp -x c++ src/chat.mm -x none $(LIB_FUZZING_ENGINE)

$(FUZZ_DIR)/%: fuzz/%.cpp $(wildcard fuzz/*.hpp) $(FUZZ_SRC) $(wildcard src/*.hpp src/*.h) src/unicode_tables.inc Makefile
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
