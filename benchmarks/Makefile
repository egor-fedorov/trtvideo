ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)

HOST_PYTHON ?= python3
HOST_PYTHON_RUN = PYTHONPATH="$(ROOT)/src$${PYTHONPATH:+:$$PYTHONPATH}" "$(HOST_PYTHON)"
PROJECT_VERSION := $(shell sed -n 's/^version = "\([^"]*\)"$$/\1/p' "$(ROOT)/pyproject.toml")
BENCHMARK_IMAGE ?= trtvideo:benchmark
# The controlled comparison and its timing cache have their own TensorRT pin.
BENCHMARK_BASE_IMAGE := nvcr.io/nvidia/tensorrt:26.08-py3@sha256:3b127f45630cd56bf43d2ef70d7f50a7ee37e42bda4ba11adaaa069af2098125
VSTRT_IMAGE ?= trtvideo:benchmark-vstrt
TAS_IMAGE ?= trtvideo:benchmark-tas

MANIFEST ?= benchmarks/workloads/realesrgan_x2plus_madrid.json
IMPLEMENTATIONS ?= benchmarks/implementations.json
VARIANT ?= 1080p
ENGINE ?=
PLAN_ENGINE ?= models/benchmarks/realesrgan-x2plus/engines/realesrgan_x2plus_$(VARIANT).engine
TAS_ENGINE ?= models/benchmarks/realesrgan-x2plus/engines/tas/realesrgan_x2plus_$(VARIANT).engine
ONNX ?= models/benchmarks/realesrgan-x2plus/onnx/realesrgan_x2plus_$(VARIANT)_fp16.onnx
TRT_TIMING_CACHE ?= models/cache/benchmark-trt11.2.1.2.cache
GPU_ID ?= 0
ARGS ?=
TRTEXEC_ARGS ?=
VSTRT_ARGS ?=
TAS_ARGS ?=
NSIGHT_ARGS ?=
EXECUTION_PROFILE ?= upstream-default
WORKLOAD_NAME := $(basename $(notdir $(MANIFEST)))
PROJECT_OUTPUT_DIR ?= artefacts/benchmarks/project/$(WORKLOAD_NAME)-$(VARIANT)
TRTVIDEO_OUTPUT_DIR ?= $(PROJECT_OUTPUT_DIR)
VSTRT_OUTPUT_DIR ?= artefacts/benchmarks/comparative/per-implementation/$(EXECUTION_PROFILE)/vstrt/$(WORKLOAD_NAME)-$(VARIANT)
TAS_OUTPUT_DIR ?= artefacts/benchmarks/comparative/per-implementation/$(EXECUTION_PROFILE)/tas/$(WORKLOAD_NAME)-$(VARIANT)
TRTEXEC_OUTPUT_DIR ?= artefacts/benchmarks/diagnostics/trtexec/$(WORKLOAD_NAME)-$(VARIANT)
NSIGHT_OUTPUT_DIR ?= artefacts/benchmarks/diagnostics/nsight/$(WORKLOAD_NAME)-$(VARIANT)
NSIGHT_FRAMES ?= 120
REPORT_IMAGE ?= trtvideo:dev
RESULTS_DIR ?= benchmarks/results/rtx-3090
PUBLISHED_RESULTS_DIRS := $(patsubst $(ROOT)/%/tuned.json,%,$(sort \
	$(wildcard $(ROOT)/benchmarks/results/*/tuned.json)))
DYNAMIC_IMAGE ?= trtvideo:typecheck-runtime
DYNAMIC_ASSET_ROOT ?= $(ROOT)
DYNAMIC_OUTPUT_ROOT ?= $(ROOT)/artefacts/benchmarks/experiments/dynamic-shapes
TUNED_PUBLICATION_SOURCE ?=
TUNED_PUBLICATION_OUTPUT ?= $(RESULTS_DIR)/tuned.json
DIAGNOSTICS_PUBLICATION_SOURCE ?=
DIAGNOSTICS_PUBLICATION_OUTPUT ?= $(RESULTS_DIR)/diagnostics.json
CAMPAIGN_NAME ?= $(WORKLOAD_NAME)-$(VARIANT)
CAMPAIGN_DIR ?= artefacts/benchmarks/comparative/campaigns/$(EXECUTION_PROFILE)/$(CAMPAIGN_NAME)
CAMPAIGN_IDLE_SECONDS ?= 10
CAMPAIGN_RUN_ARGS = --runs 1 --extra-runs 0 --idle-seconds 0
MODEL_SPACE_DIR ?= artefacts/benchmarks/comparative/quality/model-space/$(EXECUTION_PROFILE)/$(WORKLOAD_NAME)-$(VARIANT)
MODEL_SPACE_ARGS ?=
PRODUCT_OUTPUT_DIR ?= artefacts/benchmarks/comparative/quality/product-output/$(EXECUTION_PROFILE)/$(WORKLOAD_NAME)-$(VARIANT)
QUALITY_FRAMES ?= 1000
QUALITY_RUN_ARGS = --frames $(QUALITY_FRAMES) --runs 1 --extra-runs 0 --idle-seconds 0 --keep-outputs
TUNING_CONTRACT ?= benchmarks/tuning/candidates.json
TUNING_DIR ?= artefacts/benchmarks/comparative/tuning/$(WORKLOAD_NAME)-$(VARIANT)
TUNING_RESUME ?= 0
TUNING_720_DIR ?= artefacts/benchmarks/comparative/tuning/$(WORKLOAD_NAME)-720p
TUNING_1080_DIR ?= artefacts/benchmarks/comparative/tuning/$(WORKLOAD_NAME)-1080p
TUNING_MATRIX_OUTPUT ?= artefacts/benchmarks/comparative/tuning/$(WORKLOAD_NAME)-matrix.json
RESUME ?= 0

ifeq ($(strip $(PROJECT_VERSION)),)
$(error Could not read the project version from $(ROOT)/pyproject.toml)
endif

.PHONY: help build build-vstrt build-tas build-project-engine build-tas-engine prepare verify
.PHONY: run-project run-trtvideo plan-trtexec plan-vstrt plan-tas plan-nsight dry-run
.PHONY: run-trtexec run-vstrt run-tas
.PHONY: profile-nsight
.PHONY: capture-model-trtvideo
.PHONY: capture-preprocessing-vstrt capture-preprocessing-tas
.PHONY: capture-inference-vstrt capture-inference-tas preflight-tas-quality
.PHONY: compare-preprocessing compare-inference tensor-quality
.PHONY: capture-output-trtvideo capture-output-vstrt capture-output-tas
.PHONY: compare-product-output product-output-parity quality-gates
.PHONY: campaign-preflight campaign-trtvideo campaign-vstrt campaign-tas
.PHONY: aggregate-campaign run-campaign run-comparative
.PHONY: run-tuned-sweep rank-tuned run-tuned-quality run-tuned-campaign
.PHONY: verify-tuned-matrix
.PHONY: publish-tuned publish-diagnostics figures figures-check
.PHONY: investigate-dynamic-shapes

# Diagnostic only. Never read or write canonical engine/benchmark evidence.
investigate-dynamic-shapes:
	@mkdir -p "$(DYNAMIC_OUTPUT_ROOT)" "$(ROOT)/models" "$(ROOT)/videos"
	@set -eu; out=$$(mktemp -d "$(DYNAMIC_OUTPUT_ROOT)/run-XXXXXXXX"); \
	image=$$(docker image inspect --format '{{.Id}}' "$(DYNAMIC_IMAGE)"); \
	printf 'Dynamic shape investigation: %s\n' "$$out"; \
	docker run --rm --pull never --network none --gpus device=0 --pid=host \
		--cap-drop=ALL --security-opt=no-new-privileges --user "$$(id -u):$$(id -g)" \
		-e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/app/src:/app \
		-e TRTVIDEO_VCS_REF="$$(git -C "$(ROOT)" describe --always --dirty)" \
		-e TRTVIDEO_IMAGE_ID="$$image" -v "$(ROOT):/app:ro" \
		-v "$(DYNAMIC_ASSET_ROOT)/models:/app/models:ro" \
		-v "$(DYNAMIC_ASSET_ROOT)/videos:/app/videos:ro" -v "$$out:/out" \
		-w /app "$$image" python3 -m benchmarks.scripts.dynamic_shapes.run /out

help:
	@printf '%s\n' \
		'investigate-dynamic-shapes  Local SPAN static vs two bounded profile experiments' \
		'build               Build the project benchmark image' \
		'build-vstrt         Build the TensorRT 11 VapourSynth image' \
		'build-tas           Build the pinned TheAnimeScripter benchmark image' \
		'build-project-engine  Build one project TRT11 engine (ONNX/ENGINE)' \
		'build-tas-engine    Build a TAS engine with its upstream builder (ONNX/TAS_ENGINE)' \
		'prepare             Download and prepare the selected workload assets' \
		'verify              Verify the selected workload assets' \
		'dry-run             Print diagnostic and selected-profile plans' \
		'run-project         Run the project-only regression benchmark' \
		'run-comparative     Run/resume the selected-profile rotation' \
		'run-trtvideo        Run the low-level project implementation suite' \
		'run-vstrt           Run vstrt with EXECUTION_PROFILE (ENGINE required)' \
		'run-tas             Run pinned TheAnimeScripter (TAS_ENGINE required)' \
		'run-trtexec         Run the internal TensorRT diagnostic (ENGINE required)' \
		'plan-nsight         Print the project Nsight diagnostic plan' \
		'profile-nsight      Capture one project Nsight Systems trace' \
		'tensor-quality      Check shared-input inference; diagnose preprocessing' \
		'product-output-parity  Compare retained MP4 outputs with PSNR/SSIM' \
		'quality-gates       Run tensor and product-output quality gates' \
		'preflight-tas-quality Check all four TAS I/O configurations before tuning' \
		'run-tuned-sweep     Evaluate every declared tuned scheduling candidate' \
		'rank-tuned          Rebuild the tuned candidate selection report' \
		'run-tuned-quality   Fully validate winners; promote on candidate failure' \
		'run-tuned-campaign  Run the rotated campaign for validated tuned winners' \
		'verify-tuned-matrix Require valid tuned evidence for 720p and 1080p' \
		'publish-tuned       Build publication JSON from a copied tuned evidence root' \
		'publish-diagnostics Build publication JSON from copied diagnostic evidence' \
		'figures             Regenerate SVG figures for every hardware result' \
		'figures-check       Check SVG figures for every hardware result' \
		'run-campaign        Low-level comparative campaign coordinator' \
		'aggregate-campaign  Rebuild campaign.json and results.md from raw runs'

build:
	DOCKER_BUILDKIT=1 docker build \
		--build-arg BASE_IMAGE="$(BENCHMARK_BASE_IMAGE)" \
		--build-arg BUILD_DATE="$$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
		--build-arg VERSION="$(PROJECT_VERSION)" \
		--build-arg VCS_REF="$$(git -C "$(ROOT)" rev-parse HEAD)" \
		--build-arg VCS_DIRTY="$$(if test -z "$$(git -C "$(ROOT)" status --porcelain)"; then echo 0; else echo 1; fi)" \
		--target benchmark \
		-t $(BENCHMARK_IMAGE) "$(ROOT)"

build-vstrt: build
	DOCKER_BUILDKIT=1 docker build \
		--build-arg BASE_IMAGE="$(BENCHMARK_IMAGE)" \
		-f "$(ROOT)/benchmarks/docker/vstrt.Dockerfile" \
		-t $(VSTRT_IMAGE) "$(ROOT)"

build-tas:
	DOCKER_BUILDKIT=1 docker build \
		--build-arg VCS_REF="$$(git -C "$(ROOT)" rev-parse HEAD)" \
		--build-arg VCS_DIRTY="$$(if test -z "$$(git -C "$(ROOT)" status --porcelain)"; then echo 0; else echo 1; fi)" \
		-f "$(ROOT)/benchmarks/docker/tas.Dockerfile" \
		-t $(TAS_IMAGE) "$(ROOT)"

build-project-engine:
	@test -n "$(ONNX)" || (echo "ERROR: ONNX is required" >&2; exit 2)
	@test -n "$(ENGINE)" || (echo "ERROR: ENGINE is required" >&2; exit 2)
	mkdir -p "$(ROOT)/$(dir $(ENGINE))" "$(ROOT)/models/cache"
	docker run --rm --gpus all --user "$$(id -u):$$(id -g)" \
		-v "$(ROOT)/models:/app/models" \
		$(BENCHMARK_IMAGE) build-engine \
			--gpu-id $(GPU_ID) \
			/app/$(ONNX) \
			-o /app/$(ENGINE) \
			--timing-cache /app/$(TRT_TIMING_CACHE)

build-tas-engine:
	@test -n "$(ONNX)" || (echo "ERROR: ONNX is required" >&2; exit 2)
	@test -n "$(TAS_ENGINE)" || (echo "ERROR: TAS_ENGINE is required" >&2; exit 2)
	mkdir -p "$(ROOT)/$(dir $(TAS_ENGINE))"
	docker run --rm --gpus all --user "$$(id -u):$$(id -g)" \
		-e TRTVIDEO_IMAGE_REF="$(TAS_IMAGE)" \
		-e TRTVIDEO_IMAGE_ID="$$(docker image inspect --format '{{.Id}}' $(TAS_IMAGE))" \
		-v "$(ROOT)/models:/app/models" \
		$(TAS_IMAGE) python3 -m benchmarks.scripts.workloads.build_tas_engine \
			--manifest /app/$(MANIFEST) \
			--variant $(VARIANT) \
			--onnx /app/$(ONNX) \
			--output /app/$(TAS_ENGINE) \
			--gpu-id $(GPU_ID) \
			$(ARGS)

prepare:
	mkdir -p "$(ROOT)/models" "$(ROOT)/videos"
	docker run --rm --user "$$(id -u):$$(id -g)" \
		-v "$(ROOT)/models:/app/models" \
		-v "$(ROOT)/videos:/app/videos" \
		-v "$(ROOT)/benchmarks:/app/benchmarks:ro" \
		$(BENCHMARK_IMAGE) python3 -m benchmarks.scripts.workloads.prepare prepare \
			--manifest /app/$(MANIFEST) --root /app $(ARGS)

verify:
	mkdir -p "$(ROOT)/models" "$(ROOT)/videos"
	docker run --rm --user "$$(id -u):$$(id -g)" \
		-v "$(ROOT)/models:/app/models" \
		-v "$(ROOT)/videos:/app/videos" \
		-v "$(ROOT)/benchmarks:/app/benchmarks:ro" \
		$(BENCHMARK_IMAGE) python3 -m benchmarks.scripts.workloads.prepare verify \
			--manifest /app/$(MANIFEST) --root /app $(ARGS)

run-project:
	$(MAKE) run-trtvideo TRTVIDEO_OUTPUT_DIR="$(PROJECT_OUTPUT_DIR)"

run-trtvideo:
	@test -n "$(ENGINE)" || (echo "ERROR: ENGINE is required" >&2; exit 2)
	mkdir -p "$(ROOT)/models" "$(ROOT)/videos" "$(ROOT)/$(TRTVIDEO_OUTPUT_DIR)"
	docker run --rm --gpus all --user "$$(id -u):$$(id -g)" \
		-e TRTVIDEO_BENCHMARK_TIMEOUT_SECONDS \
		-e TRTVIDEO_IMAGE_REF="$(BENCHMARK_IMAGE)" \
		-e TRTVIDEO_IMAGE_ID="$$(docker image inspect --format '{{.Id}}' $(BENCHMARK_IMAGE))" \
		-v "$(ROOT)/models:/app/models" \
		-v "$(ROOT)/videos:/app/videos" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(BENCHMARK_IMAGE) python3 -m benchmarks.scripts.runners.trtvideo \
			--manifest /app/$(MANIFEST) \
			--variant $(VARIANT) \
			--engine /app/$(ENGINE) \
			--gpu-id $(GPU_ID) \
			--output-dir /app/$(TRTVIDEO_OUTPUT_DIR) \
			$(ARGS)

plan-trtexec:
	mkdir -p "$(ROOT)/artefacts/benchmarks"
	docker run --rm --user "$$(id -u):$$(id -g)" \
		-v "$(ROOT)/models:/app/models:ro" \
		-v "$(ROOT)/benchmarks:/app/benchmarks:ro" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(BENCHMARK_IMAGE) python3 -m benchmarks.scripts.runners.trtexec \
			--manifest /app/$(MANIFEST) \
			--implementations /app/$(IMPLEMENTATIONS) \
			--variant $(VARIANT) \
			--engine /app/$(or $(ENGINE),$(PLAN_ENGINE)) \
			--gpu-id $(GPU_ID) \
			--output-dir /app/$(TRTEXEC_OUTPUT_DIR) \
			--dry-run $(ARGS) $(TRTEXEC_ARGS)

plan-vstrt:
	mkdir -p "$(ROOT)/artefacts/benchmarks"
	docker run --rm --user "$$(id -u):$$(id -g)" \
		-v "$(ROOT)/models:/app/models:ro" \
		-v "$(ROOT)/videos:/app/videos:ro" \
		-v "$(ROOT)/benchmarks:/app/benchmarks:ro" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(VSTRT_IMAGE) python3 -m benchmarks.scripts.runners.vstrt \
			--manifest /app/$(MANIFEST) \
			--implementations /app/$(IMPLEMENTATIONS) \
			--variant $(VARIANT) \
			--engine /app/$(or $(ENGINE),$(PLAN_ENGINE)) \
			--gpu-id $(GPU_ID) \
			--output-dir /app/$(VSTRT_OUTPUT_DIR) \
			--execution-profile $(EXECUTION_PROFILE) \
			--dry-run $(ARGS) $(VSTRT_ARGS)

plan-tas:
	mkdir -p "$(ROOT)/artefacts/benchmarks"
	docker run --rm --network none --user "$$(id -u):$$(id -g)" \
		-v "$(ROOT)/models:/app/models:ro" \
		-v "$(ROOT)/videos:/app/videos:ro" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(TAS_IMAGE) python3 -m benchmarks.scripts.runners.tas \
			--manifest /app/$(MANIFEST) \
			--implementations /app/$(IMPLEMENTATIONS) \
			--variant $(VARIANT) \
			--engine /app/$(TAS_ENGINE) \
			--gpu-id $(GPU_ID) \
			--output-dir /app/$(TAS_OUTPUT_DIR) \
			--execution-profile $(EXECUTION_PROFILE) \
			--dry-run $(ARGS) $(TAS_ARGS)

dry-run: plan-trtexec plan-vstrt plan-tas

plan-nsight:
	mkdir -p "$(ROOT)/artefacts/benchmarks"
	docker run --rm --user "$$(id -u):$$(id -g)" \
		-e TRTVIDEO_IMAGE_REF="$(BENCHMARK_IMAGE)" \
		-e TRTVIDEO_IMAGE_ID="$$(docker image inspect --format '{{.Id}}' $(BENCHMARK_IMAGE))" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(BENCHMARK_IMAGE) python3 -m benchmarks.scripts.diagnostics.nsight \
			--manifest /app/$(MANIFEST) \
			--variant $(VARIANT) \
			--engine /app/$(or $(ENGINE),$(PLAN_ENGINE)) \
			--gpu-id $(GPU_ID) \
			--frames $(NSIGHT_FRAMES) \
			--output-dir /app/$(NSIGHT_OUTPUT_DIR) \
			--dry-run $(NSIGHT_ARGS)

run-trtexec:
	@test -n "$(ENGINE)" || (echo "ERROR: ENGINE is required" >&2; exit 2)
	mkdir -p "$(ROOT)/models" "$(ROOT)/$(TRTEXEC_OUTPUT_DIR)"
	docker run --rm --gpus all --user "$$(id -u):$$(id -g)" \
		-e TRTVIDEO_BENCHMARK_TIMEOUT_SECONDS \
		-e TRTVIDEO_IMAGE_REF="$(BENCHMARK_IMAGE)" \
		-e TRTVIDEO_IMAGE_ID="$$(docker image inspect --format '{{.Id}}' $(BENCHMARK_IMAGE))" \
		-v "$(ROOT)/models:/app/models:ro" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(BENCHMARK_IMAGE) python3 -m benchmarks.scripts.runners.trtexec \
			--manifest /app/$(MANIFEST) \
			--implementations /app/$(IMPLEMENTATIONS) \
			--variant $(VARIANT) \
			--engine /app/$(ENGINE) \
			--gpu-id $(GPU_ID) \
			--output-dir /app/$(TRTEXEC_OUTPUT_DIR) \
			$(ARGS) $(TRTEXEC_ARGS)

run-vstrt:
	@test -n "$(ENGINE)" || (echo "ERROR: ENGINE is required" >&2; exit 2)
	mkdir -p "$(ROOT)/models" "$(ROOT)/videos" "$(ROOT)/$(VSTRT_OUTPUT_DIR)"
	docker run --rm --gpus all --user "$$(id -u):$$(id -g)" \
		-e TRTVIDEO_BENCHMARK_TIMEOUT_SECONDS \
		-e TRTVIDEO_IMAGE_REF="$(VSTRT_IMAGE)" \
		-e TRTVIDEO_IMAGE_ID="$$(docker image inspect --format '{{.Id}}' $(VSTRT_IMAGE))" \
		-v "$(ROOT)/models:/app/models:ro" \
		-v "$(ROOT)/videos:/app/videos:ro" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(VSTRT_IMAGE) python3 -m benchmarks.scripts.runners.vstrt \
			--manifest /app/$(MANIFEST) \
			--implementations /app/$(IMPLEMENTATIONS) \
			--variant $(VARIANT) \
			--engine /app/$(ENGINE) \
			--gpu-id $(GPU_ID) \
			--output-dir /app/$(VSTRT_OUTPUT_DIR) \
			--execution-profile $(EXECUTION_PROFILE) \
			$(ARGS) $(VSTRT_ARGS)

run-tas:
	@test -n "$(TAS_ENGINE)" || (echo "ERROR: TAS_ENGINE is required" >&2; exit 2)
	mkdir -p "$(ROOT)/models" "$(ROOT)/videos" "$(ROOT)/$(TAS_OUTPUT_DIR)"
	docker run --rm --network none --gpus all --user "$$(id -u):$$(id -g)" \
		-e TRTVIDEO_BENCHMARK_TIMEOUT_SECONDS \
		-e TRTVIDEO_IMAGE_REF="$(TAS_IMAGE)" \
		-e TRTVIDEO_IMAGE_ID="$$(docker image inspect --format '{{.Id}}' $(TAS_IMAGE))" \
		-v "$(ROOT)/models:/app/models:ro" \
		-v "$(ROOT)/videos:/app/videos:ro" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(TAS_IMAGE) python3 -m benchmarks.scripts.runners.tas \
			--manifest /app/$(MANIFEST) \
			--implementations /app/$(IMPLEMENTATIONS) \
			--variant $(VARIANT) \
			--engine /app/$(TAS_ENGINE) \
			--gpu-id $(GPU_ID) \
			--output-dir /app/$(TAS_OUTPUT_DIR) \
			--execution-profile $(EXECUTION_PROFILE) \
			$(ARGS) $(TAS_ARGS)

profile-nsight:
	@test -n "$(ENGINE)" || (echo "ERROR: ENGINE is required" >&2; exit 2)
	mkdir -p "$(ROOT)/models" "$(ROOT)/videos" "$(ROOT)/$(NSIGHT_OUTPUT_DIR)"
	docker run --rm --gpus all --user "$$(id -u):$$(id -g)" \
		-e TRTVIDEO_IMAGE_REF="$(BENCHMARK_IMAGE)" \
		-e TRTVIDEO_IMAGE_ID="$$(docker image inspect --format '{{.Id}}' $(BENCHMARK_IMAGE))" \
		-v "$(ROOT)/models:/app/models:ro" \
		-v "$(ROOT)/videos:/app/videos:ro" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(BENCHMARK_IMAGE) python3 -m benchmarks.scripts.diagnostics.nsight \
			--manifest /app/$(MANIFEST) \
			--variant $(VARIANT) \
			--engine /app/$(ENGINE) \
			--gpu-id $(GPU_ID) \
			--frames $(NSIGHT_FRAMES) \
			--output-dir /app/$(NSIGHT_OUTPUT_DIR) \
			$(NSIGHT_ARGS)

capture-model-trtvideo:
	@test -n "$(ENGINE)" || (echo "ERROR: ENGINE is required" >&2; exit 2)
	mkdir -p "$(ROOT)/models" "$(ROOT)/videos" "$(ROOT)/$(MODEL_SPACE_DIR)/production/trtvideo"
	docker run --rm --gpus all --user "$$(id -u):$$(id -g)" \
		-e TRTVIDEO_IMAGE_REF="$(BENCHMARK_IMAGE)" \
		-e TRTVIDEO_IMAGE_ID="$$(docker image inspect --format '{{.Id}}' $(BENCHMARK_IMAGE))" \
		-v "$(ROOT)/models:/app/models:ro" \
		-v "$(ROOT)/videos:/app/videos:ro" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(BENCHMARK_IMAGE) python3 -m benchmarks.scripts.quality.capture_trtvideo \
			--manifest /app/$(MANIFEST) \
			--variant $(VARIANT) \
			--engine /app/$(ENGINE) \
			--gpu-id $(GPU_ID) \
			--execution-profile $(EXECUTION_PROFILE) \
			--output-dir /app/$(MODEL_SPACE_DIR)/production/trtvideo \
			$(MODEL_SPACE_ARGS)

capture-preprocessing-vstrt:
	@test -n "$(ENGINE)" || (echo "ERROR: ENGINE is required" >&2; exit 2)
	mkdir -p "$(ROOT)/models" "$(ROOT)/videos" "$(ROOT)/$(MODEL_SPACE_DIR)/production/vstrt"
	docker run --rm --gpus all --user "$$(id -u):$$(id -g)" \
		-e TRTVIDEO_IMAGE_REF="$(VSTRT_IMAGE)" \
		-e TRTVIDEO_IMAGE_ID="$$(docker image inspect --format '{{.Id}}' $(VSTRT_IMAGE))" \
		-v "$(ROOT)/models:/app/models:ro" \
		-v "$(ROOT)/videos:/app/videos:ro" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(VSTRT_IMAGE) python3 -m benchmarks.scripts.quality.capture_vspipe \
			--implementation vstrt \
			--manifest /app/$(MANIFEST) \
			--implementations /app/$(IMPLEMENTATIONS) \
			--variant $(VARIANT) \
			--engine /app/$(ENGINE) \
			--script /app/benchmarks/vstrt/upscale.vpy \
			--gpu-id $(GPU_ID) \
			--execution-profile $(EXECUTION_PROFILE) \
			--output-dir /app/$(MODEL_SPACE_DIR)/production/vstrt \
			$(MODEL_SPACE_ARGS) $(VSTRT_ARGS)

capture-preprocessing-tas:
	@test -n "$(TAS_ENGINE)" || (echo "ERROR: TAS_ENGINE is required" >&2; exit 2)
	mkdir -p "$(ROOT)/models" "$(ROOT)/videos" "$(ROOT)/$(MODEL_SPACE_DIR)/production/tas"
	docker run --rm --network none --gpus all --user "$$(id -u):$$(id -g)" \
		-e TRTVIDEO_IMAGE_REF="$(TAS_IMAGE)" \
		-e TRTVIDEO_IMAGE_ID="$$(docker image inspect --format '{{.Id}}' $(TAS_IMAGE))" \
		-v "$(ROOT)/models:/app/models:ro" \
		-v "$(ROOT)/videos:/app/videos:ro" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(TAS_IMAGE) python3 -m benchmarks.scripts.quality.capture_tas \
			--implementation tas \
			--manifest /app/$(MANIFEST) \
			--implementations /app/$(IMPLEMENTATIONS) \
			--variant $(VARIANT) \
			--engine /app/$(TAS_ENGINE) \
			--gpu-id $(GPU_ID) \
			--execution-profile $(EXECUTION_PROFILE) \
			--output-dir /app/$(MODEL_SPACE_DIR)/production/tas \
			$(MODEL_SPACE_ARGS) $(TAS_ARGS)

capture-inference-vstrt:
	@test -n "$(ENGINE)" || (echo "ERROR: ENGINE is required" >&2; exit 2)
	mkdir -p "$(ROOT)/models" "$(ROOT)/videos" "$(ROOT)/$(MODEL_SPACE_DIR)/inference/vstrt"
	docker run --rm --gpus all --user "$$(id -u):$$(id -g)" \
		-e TRTVIDEO_IMAGE_REF="$(VSTRT_IMAGE)" \
		-e TRTVIDEO_IMAGE_ID="$$(docker image inspect --format '{{.Id}}' $(VSTRT_IMAGE))" \
		-v "$(ROOT)/models:/app/models:ro" \
		-v "$(ROOT)/videos:/app/videos:ro" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(VSTRT_IMAGE) python3 -m benchmarks.scripts.quality.capture_vspipe \
			--implementation vstrt \
			--manifest /app/$(MANIFEST) \
			--implementations /app/$(IMPLEMENTATIONS) \
			--variant $(VARIANT) \
			--engine /app/$(ENGINE) \
			--script /app/benchmarks/vstrt/upscale.vpy \
			--gpu-id $(GPU_ID) \
			--execution-profile $(EXECUTION_PROFILE) \
			--shared-input-manifest /app/$(MODEL_SPACE_DIR)/production/trtvideo/manifest.json \
			--output-dir /app/$(MODEL_SPACE_DIR)/inference/vstrt \
			$(MODEL_SPACE_ARGS) $(VSTRT_ARGS)

capture-inference-tas:
	@test -n "$(TAS_ENGINE)" || (echo "ERROR: TAS_ENGINE is required" >&2; exit 2)
	mkdir -p "$(ROOT)/models" "$(ROOT)/videos" "$(ROOT)/$(MODEL_SPACE_DIR)/inference/tas"
	docker run --rm --network none --gpus all --user "$$(id -u):$$(id -g)" \
		-e TRTVIDEO_IMAGE_REF="$(TAS_IMAGE)" \
		-e TRTVIDEO_IMAGE_ID="$$(docker image inspect --format '{{.Id}}' $(TAS_IMAGE))" \
		-v "$(ROOT)/models:/app/models:ro" \
		-v "$(ROOT)/videos:/app/videos:ro" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(TAS_IMAGE) python3 -m benchmarks.scripts.quality.capture_tas \
			--implementation tas \
			--manifest /app/$(MANIFEST) \
			--implementations /app/$(IMPLEMENTATIONS) \
			--variant $(VARIANT) \
			--engine /app/$(TAS_ENGINE) \
			--gpu-id $(GPU_ID) \
			--execution-profile $(EXECUTION_PROFILE) \
			--shared-input-manifest /app/$(MODEL_SPACE_DIR)/production/trtvideo/manifest.json \
			--output-dir /app/$(MODEL_SPACE_DIR)/inference/tas \
			$(MODEL_SPACE_ARGS) $(TAS_ARGS)

compare-preprocessing:
	docker run --rm --user "$$(id -u):$$(id -g)" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(BENCHMARK_IMAGE) python3 -m benchmarks.scripts.quality.compare_preprocessing \
			--manifest /app/$(MANIFEST) \
			--variant $(VARIANT) \
			--reference /app/$(MODEL_SPACE_DIR)/production/trtvideo/manifest.json \
			--candidate /app/$(MODEL_SPACE_DIR)/production/vstrt/manifest.json \
			--candidate /app/$(MODEL_SPACE_DIR)/production/tas/manifest.json \
			--output /app/$(MODEL_SPACE_DIR)/preprocessing-diagnostic.json

compare-inference:
	docker run --rm --user "$$(id -u):$$(id -g)" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(BENCHMARK_IMAGE) python3 -m benchmarks.scripts.quality.compare_inference \
			--manifest /app/$(MANIFEST) \
			--variant $(VARIANT) \
			--reference /app/$(MODEL_SPACE_DIR)/production/trtvideo/manifest.json \
			--candidate /app/$(MODEL_SPACE_DIR)/inference/vstrt/manifest.json \
			--candidate /app/$(MODEL_SPACE_DIR)/inference/tas/manifest.json \
			--output /app/$(MODEL_SPACE_DIR)/inference-parity.json

tensor-quality:
	@printf '[quality:tensors 1/7] Capture trtvideo production tensors\n'
	$(MAKE) capture-model-trtvideo
	@printf '[quality:tensors 2/7] Capture vs-mlrt production preprocessing\n'
	$(MAKE) capture-preprocessing-vstrt
	@printf '[quality:tensors 3/7] Capture TheAnimeScripter production preprocessing\n'
	$(MAKE) capture-preprocessing-tas
	@printf '[quality:tensors 4/7] Record preprocessing diagnostic\n'
	$(MAKE) compare-preprocessing
	@printf '[quality:tensors 5/7] Run vs-mlrt from shared RGB tensors\n'
	$(MAKE) capture-inference-vstrt
	@printf '[quality:tensors 6/7] Run TheAnimeScripter from shared RGB tensors\n'
	$(MAKE) capture-inference-tas
	@printf '[quality:tensors 7/7] Validate shared-input inference parity\n'
	$(MAKE) compare-inference

capture-output-trtvideo:
	$(MAKE) run-trtvideo \
		TRTVIDEO_OUTPUT_DIR="$(PRODUCT_OUTPUT_DIR)/trtvideo" \
		ARGS="$(QUALITY_RUN_ARGS)"

capture-output-vstrt:
	$(MAKE) run-vstrt \
		VSTRT_OUTPUT_DIR="$(PRODUCT_OUTPUT_DIR)/vstrt" \
		ARGS="$(QUALITY_RUN_ARGS)"

capture-output-tas:
	$(MAKE) run-tas \
		TAS_OUTPUT_DIR="$(PRODUCT_OUTPUT_DIR)/tas" \
		ARGS="$(QUALITY_RUN_ARGS)"

compare-product-output:
	docker run --rm --user "$$(id -u):$$(id -g)" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(BENCHMARK_IMAGE) python3 -m benchmarks.scripts.quality.compare_product_output \
			--manifest /app/$(MANIFEST) \
			--variant $(VARIANT) \
			--reference /app/$(PRODUCT_OUTPUT_DIR)/trtvideo/run-01/manifest.json \
			--candidate /app/$(PRODUCT_OUTPUT_DIR)/vstrt/run-01/manifest.json \
			--candidate /app/$(PRODUCT_OUTPUT_DIR)/tas/run-01/manifest.json \
			--output /app/$(PRODUCT_OUTPUT_DIR)/product-output-parity.json \
			--root /app

product-output-parity:
	@printf '[quality:product-output 1/4] Run trtvideo quality output\n'
	$(MAKE) capture-output-trtvideo
	@printf '[quality:product-output 2/4] Run vs-mlrt quality output\n'
	$(MAKE) capture-output-vstrt
	@printf '[quality:product-output 3/4] Run TheAnimeScripter quality output\n'
	$(MAKE) capture-output-tas
	@printf '[quality:product-output 4/4] Compare decoded outputs\n'
	$(MAKE) compare-product-output

quality-gates: tensor-quality product-output-parity

preflight-tas-quality:
	@test -n "$(ENGINE)" || (echo "ERROR: ENGINE is required" >&2; exit 2)
	@test -n "$(TAS_ENGINE)" || (echo "ERROR: TAS_ENGINE is required" >&2; exit 2)
	cd "$(ROOT)" && $(HOST_PYTHON_RUN) -m benchmarks.scripts.quality.preflight_tas \
		--root "$(ROOT)" \
		--manifest "$(MANIFEST)" \
		--variant "$(VARIANT)" \
		--engine "$(ENGINE)" \
		--tas-engine "$(TAS_ENGINE)" \
		--gpu-id "$(GPU_ID)" \
		--output-dir "$(TUNING_DIR)/tas-preflight"

run-tuned-sweep:
	cd "$(ROOT)" && $(HOST_PYTHON_RUN) -m benchmarks.scripts.tuning.workflow sweep \
		--contract "$(TUNING_CONTRACT)" \
		--manifest "$(MANIFEST)" \
		--variant "$(VARIANT)" \
		--engine "$(ENGINE)" \
		--tas-engine "$(TAS_ENGINE)" \
		--gpu-id "$(GPU_ID)" \
		--sweep-dir "$(TUNING_DIR)" \
		$(if $(filter 1,$(TUNING_RESUME)),--resume,)

rank-tuned:
	cd "$(ROOT)" && $(HOST_PYTHON_RUN) -m benchmarks.scripts.tuning.rank \
		--contract "$(TUNING_CONTRACT)" \
		--manifest "$(MANIFEST)" \
		--variant "$(VARIANT)" \
		--sweep-dir "$(TUNING_DIR)" \
		--root "$(ROOT)" \
		--output "$(TUNING_DIR)/selection.json" \
		--disqualifications "$(TUNING_DIR)/disqualifications.json"

run-tuned-quality:
	cd "$(ROOT)" && $(HOST_PYTHON_RUN) -m benchmarks.scripts.tuning.workflow quality \
		--contract "$(TUNING_CONTRACT)" \
		--manifest "$(MANIFEST)" \
		--variant "$(VARIANT)" \
		--engine "$(ENGINE)" \
		--tas-engine "$(TAS_ENGINE)" \
		--gpu-id "$(GPU_ID)" \
		--sweep-dir "$(TUNING_DIR)"

run-tuned-campaign:
	cd "$(ROOT)" && $(HOST_PYTHON_RUN) -m benchmarks.scripts.tuning.workflow campaign \
		--contract "$(TUNING_CONTRACT)" \
		--manifest "$(MANIFEST)" \
		--variant "$(VARIANT)" \
		--engine "$(ENGINE)" \
		--tas-engine "$(TAS_ENGINE)" \
		--gpu-id "$(GPU_ID)" \
		--sweep-dir "$(TUNING_DIR)" \
		$(if $(filter 1,$(RESUME)),--resume,)

verify-tuned-matrix:
	cd "$(ROOT)" && $(HOST_PYTHON_RUN) -m benchmarks.scripts.tuning.matrix \
		--root "$(ROOT)" \
		--campaign-720p "$(TUNING_720_DIR)/final-campaign.json" \
		--campaign-1080p "$(TUNING_1080_DIR)/final-campaign.json" \
		--output "$(TUNING_MATRIX_OUTPUT)"

publish-tuned:
	@test -n "$(TUNED_PUBLICATION_SOURCE)" || \
		{ echo 'ERROR: set TUNED_PUBLICATION_SOURCE relative to the repository root' >&2; exit 2; }
	docker run --rm --user "$$(id -u):$$(id -g)" \
		-e PYTHONPATH=/app \
		-v "$(ROOT):/app" \
		$(REPORT_IMAGE) python3 -m benchmarks.scripts.report.publish_tuned \
			--source-dir /app/$(TUNED_PUBLICATION_SOURCE) \
			--output /app/$(TUNED_PUBLICATION_OUTPUT)

publish-diagnostics:
	@test -n "$(DIAGNOSTICS_PUBLICATION_SOURCE)" || \
		{ echo 'ERROR: set DIAGNOSTICS_PUBLICATION_SOURCE relative to the repository root' >&2; exit 2; }
	docker run --rm --user "$$(id -u):$$(id -g)" \
		-e PYTHONPATH=/app \
		-v "$(ROOT):/app" \
		$(REPORT_IMAGE) python3 -m benchmarks.scripts.report.publish_diagnostics \
			--source-dir /app/$(DIAGNOSTICS_PUBLICATION_SOURCE) \
			--output /app/$(DIAGNOSTICS_PUBLICATION_OUTPUT)

figures:
	@test -n "$(PUBLISHED_RESULTS_DIRS)" || \
		{ echo 'ERROR: no published tuned results found' >&2; exit 2; }
	@set -eu; \
	for results_dir in $(PUBLISHED_RESULTS_DIRS); do \
		docker run --rm --user "$$(id -u):$$(id -g)" \
			-e HOME=/tmp \
			-e MPLCONFIGDIR=/tmp/matplotlib \
			-e XDG_CACHE_HOME=/tmp/cache \
			-e PYTHONPATH=/app \
			-v "$(ROOT):/app" \
			$(REPORT_IMAGE) python3 -m benchmarks.scripts.report.figures \
				--results-dir "/app/$$results_dir" \
				--output-dir "/app/$$results_dir/figures"; \
	done

figures-check:
	@test -n "$(PUBLISHED_RESULTS_DIRS)" || \
		{ echo 'ERROR: no published tuned results found' >&2; exit 2; }
	@set -eu; \
	for results_dir in $(PUBLISHED_RESULTS_DIRS); do \
		docker run --rm --user "$$(id -u):$$(id -g)" \
			-e HOME=/tmp \
			-e MPLCONFIGDIR=/tmp/matplotlib \
			-e XDG_CACHE_HOME=/tmp/cache \
			-e PYTHONPATH=/app \
			-v "$(ROOT):/app:ro" \
			$(REPORT_IMAGE) python3 -m benchmarks.scripts.report.figures \
				--results-dir "/app/$$results_dir" \
				--output-dir "/app/$$results_dir/figures" \
				--check; \
	done

campaign-preflight:
	@case "$(EXECUTION_PROFILE)" in \
		upstream-default|tuned) ;; \
		*) echo "ERROR: unknown EXECUTION_PROFILE: $(EXECUTION_PROFILE)" >&2; exit 2 ;; \
	esac
	@command -v "$(HOST_PYTHON)" >/dev/null 2>&1 || \
		(echo "ERROR: comparative campaign requires host Python >= 3.10,<3.13; not found: $(HOST_PYTHON)" >&2; exit 2)
	@"$(HOST_PYTHON)" -c \
		'import sys; version = sys.version_info[:2]; raise SystemExit(0 if (3, 10) <= version < (3, 13) else 1)' || \
		(echo "ERROR: comparative campaign requires host Python >= 3.10,<3.13 ($(HOST_PYTHON))" >&2; exit 2)
	@test -n "$(ENGINE)" || (echo "ERROR: ENGINE is required" >&2; exit 2)
	@test -n "$(TAS_ENGINE)" || (echo "ERROR: TAS_ENGINE is required" >&2; exit 2)
	@test -f "$(ROOT)/$(ENGINE)" || (echo "ERROR: ENGINE not found: $(ENGINE)" >&2; exit 2)
	@test -f "$(ROOT)/$(TAS_ENGINE)" || (echo "ERROR: TAS_ENGINE not found: $(TAS_ENGINE)" >&2; exit 2)
	@test -z "$$(git -C "$(ROOT)" status --porcelain)" || \
		(echo "ERROR: campaign requires a clean worktree" >&2; exit 2)
	@if test -e "$(ROOT)/$(CAMPAIGN_DIR)" && test "$(RESUME)" != "1"; then \
		echo "ERROR: campaign directory exists; use RESUME=1 or choose CAMPAIGN_NAME" >&2; \
		exit 2; \
	fi
	@revision="$$(git -C "$(ROOT)" rev-parse HEAD)"; \
	for image in "$(BENCHMARK_IMAGE)" "$(VSTRT_IMAGE)" "$(TAS_IMAGE)"; do \
		docker run --rm -e EXPECTED_REVISION="$$revision" "$$image" sh -c \
			'test "$$TRTVIDEO_BUILD_REVISION" = "$$EXPECTED_REVISION" && test "$$TRTVIDEO_BUILD_DIRTY" = "0"' || { \
			echo "ERROR: $$image was not built from clean revision $$revision" >&2; \
			exit 2; \
		}; \
	done

campaign-trtvideo:
	@output="$(ROOT)/$(CAMPAIGN_DIR)/trtvideo/round-$(ROUND)"; \
	manifest="$$output/run-01/manifest.json"; \
	if test -f "$$manifest"; then \
		test "$(RESUME)" = "1" || exit 2; \
		grep -q '"status": "valid"' "$$manifest" || { echo "ERROR: invalid existing $$manifest" >&2; exit 2; }; \
		echo "Resume: trtvideo round $(ROUND) is already valid"; \
	elif test -e "$$output"; then \
		echo "ERROR: partial trtvideo round $(ROUND); remove $$output before resume" >&2; exit 2; \
	else \
		$(MAKE) run-trtvideo TRTVIDEO_OUTPUT_DIR="$(CAMPAIGN_DIR)/trtvideo/round-$(ROUND)" \
			ARGS="$(CAMPAIGN_RUN_ARGS)"; \
	fi

campaign-vstrt:
	@output="$(ROOT)/$(CAMPAIGN_DIR)/vstrt/round-$(ROUND)"; \
	manifest="$$output/run-01/manifest.json"; \
	if test -f "$$manifest"; then \
		test "$(RESUME)" = "1" || exit 2; \
		grep -q '"status": "valid"' "$$manifest" || { echo "ERROR: invalid existing $$manifest" >&2; exit 2; }; \
		echo "Resume: vstrt round $(ROUND) is already valid"; \
	elif test -e "$$output"; then \
		echo "ERROR: partial vstrt round $(ROUND); remove $$output before resume" >&2; exit 2; \
	else \
		$(MAKE) run-vstrt VSTRT_OUTPUT_DIR="$(CAMPAIGN_DIR)/vstrt/round-$(ROUND)" \
			ARGS="$(CAMPAIGN_RUN_ARGS)"; \
	fi

campaign-tas:
	@output="$(ROOT)/$(CAMPAIGN_DIR)/tas/round-$(ROUND)"; \
	manifest="$$output/run-01/manifest.json"; \
	if test -f "$$manifest"; then \
		test "$(RESUME)" = "1" || exit 2; \
		grep -q '"status": "valid"' "$$manifest" || { echo "ERROR: invalid existing $$manifest" >&2; exit 2; }; \
		echo "Resume: TheAnimeScripter round $(ROUND) is already valid"; \
	elif test -e "$$output"; then \
		echo "ERROR: partial TheAnimeScripter round $(ROUND); remove $$output before resume" >&2; exit 2; \
	else \
		$(MAKE) run-tas TAS_OUTPUT_DIR="$(CAMPAIGN_DIR)/tas/round-$(ROUND)" \
			ARGS="$(CAMPAIGN_RUN_ARGS)"; \
	fi

aggregate-campaign:
	docker run --rm --user "$$(id -u):$$(id -g)" \
		-v "$(ROOT)/benchmarks:/app/benchmarks:ro" \
		-v "$(ROOT)/artefacts:/app/artefacts" \
		$(BENCHMARK_IMAGE) python3 -m benchmarks.scripts.campaign.aggregate \
			--campaign-dir /app/$(CAMPAIGN_DIR) \
			--root /app \
			--idle-seconds $(CAMPAIGN_IDLE_SECONDS) \
			--execution-profile $(EXECUTION_PROFILE) \
			$(if $(wildcard $(ROOT)/$(MODEL_SPACE_DIR)/inference-parity.json),--inference-report /app/$(MODEL_SPACE_DIR)/inference-parity.json) \
			$(if $(wildcard $(ROOT)/$(MODEL_SPACE_DIR)/preprocessing-diagnostic.json),--preprocessing-report /app/$(MODEL_SPACE_DIR)/preprocessing-diagnostic.json) \
			$(if $(wildcard $(ROOT)/$(PRODUCT_OUTPUT_DIR)/product-output-parity.json),--product-output-report /app/$(PRODUCT_OUTPUT_DIR)/product-output-parity.json) \
			$(ARGS)

run-campaign: campaign-preflight
	cd "$(ROOT)" && $(HOST_PYTHON_RUN) -m benchmarks.scripts.campaign.run \
		--campaign-dir "$(ROOT)/$(CAMPAIGN_DIR)" \
		--make-campaign-dir "$(CAMPAIGN_DIR)" \
		--benchmarks-dir "$(ROOT)/benchmarks" \
		--idle-seconds "$(CAMPAIGN_IDLE_SECONDS)" \
		--execution-profile "$(EXECUTION_PROFILE)" \
		--vstrt-arguments="$(VSTRT_ARGS)" \
		--tas-arguments="$(TAS_ARGS)" \
		$(if $(filter 1,$(RESUME)),--resume,)

run-comparative: run-campaign
