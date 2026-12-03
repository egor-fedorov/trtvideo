IMAGE ?= trtvideo:latest
MODEL_TOOLS_IMAGE ?= trtvideo:model-tools
DEV_IMAGE ?= trtvideo:dev
TYPECHECK_RUNTIME_IMAGE ?= trtvideo:typecheck-runtime
DOCKER_RUN ?= docker run --rm --user "$$(id -u):$$(id -g)" -e HOME=/tmp -e PYTHONPATH=/app/src -v "$$PWD:/app"
PROJECT_VERSION := $(shell sed -n 's/^version = "\([^"]*\)"$$/\1/p' pyproject.toml)
DEMO_DIR := $(CURDIR)/.demo
DEMO_GPU_ID ?= 0
DEMO_FORCE ?= 0
DEMO_FORCE_ARG = $(if $(filter 1 true yes,$(DEMO_FORCE)),--force,)

ifeq ($(strip $(PROJECT_VERSION)),)
$(error Could not read the project version from pyproject.toml)
endif

.PHONY: build build-model-tools build-dev build-typecheck-runtime demo demo-clean figures figures-check format format-check lint typecheck typecheck-mypy typecheck-ty typecheck-contracts typecheck-runtime compile test test-unit test-media-integration test-export-integration test-release-gpu check cli-smoke shell

build:
	DOCKER_BUILDKIT=1 docker build \
		--build-arg BUILD_DATE="$$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
		--build-arg VERSION="$(PROJECT_VERSION)" \
		--build-arg VCS_REF="$$(git rev-parse HEAD)" \
		--build-arg VCS_DIRTY="$$(if test -z "$$(git status --porcelain)"; then echo 0; else echo 1; fi)" \
		--build-arg IMAGE_REFERENCE="$(IMAGE)" \
		--target production \
		-t $(IMAGE) .

build-model-tools:
	DOCKER_BUILDKIT=1 docker build \
		--build-arg BUILD_DATE="$$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
		--build-arg VERSION="$(PROJECT_VERSION)" \
		--build-arg VCS_REF="$$(git rev-parse HEAD)" \
		--build-arg VCS_DIRTY="$$(if test -z "$$(git status --porcelain)"; then echo 0; else echo 1; fi)" \
		--build-arg IMAGE_REFERENCE="$(MODEL_TOOLS_IMAGE)" \
		--target model-tools \
		-t $(MODEL_TOOLS_IMAGE) .

build-dev:
	DOCKER_BUILDKIT=1 docker build \
		-f docker/checks.Dockerfile \
		-t $(DEV_IMAGE) .

.PHONY: check-dockerfiles check-benchmark-abi
check-benchmark-abi:
	bash tests/gpu/check-benchmark-abi.sh

check-dockerfiles:
	docker buildx build --check .
	docker buildx build --check -f docker/checks.Dockerfile .
	docker buildx build --check -f benchmarks/docker/tas.Dockerfile .
	docker buildx build --check -f benchmarks/docker/vstrt.Dockerfile --build-arg BASE_IMAGE="$(file <benchmarks/docker/base-image.txt)" .

build-typecheck-runtime:
	DOCKER_BUILDKIT=1 docker build \
		--build-arg INSTALL_DEV=1 \
		--build-arg VERSION="$(PROJECT_VERSION)" \
		--build-arg VCS_REF="$$(git rev-parse HEAD)" \
		--build-arg VCS_DIRTY="$$(if test -z "$$(git status --porcelain)"; then echo 0; else echo 1; fi)" \
		--target benchmark \
		-t $(TYPECHECK_RUNTIME_IMAGE) .

demo: build-model-tools
	mkdir -p "$(DEMO_DIR)"
	docker run --rm --gpus all \
		--user "$$(id -u):$$(id -g)" \
		-e HOME=/tmp \
		-v "$(DEMO_DIR):/app/.demo" \
		$(MODEL_TOOLS_IMAGE) trtvideo demo \
			--root /app/.demo \
			--gpu-id "$(DEMO_GPU_ID)" $(DEMO_FORCE_ARG)
	@printf 'Validated output: %s/output/demo_1440p.mp4\n' "$(DEMO_DIR)"

demo-clean:
	@test "$(abspath $(DEMO_DIR))" = "$(CURDIR)/.demo" || \
		{ printf 'Refusing to remove unexpected DEMO_DIR: %s\n' "$(DEMO_DIR)"; exit 2; }
	rm -rf "$(DEMO_DIR)"

figures figures-check:
	docker run --rm --user "$$(id -u):$$(id -g)" -e HOME=/tmp -e MPLCONFIGDIR=/tmp/matplotlib \
		-e XDG_CACHE_HOME=/tmp/cache -v "$(CURDIR):/app$(if $(filter figures-check,$@),:ro)" \
		$(DEV_IMAGE) python3 -m benchmarks.scripts.report.figures --all $(if $(filter figures-check,$@),--check)

format:
	$(DOCKER_RUN) $(DEV_IMAGE) ruff check --select I --fix .
	$(DOCKER_RUN) $(DEV_IMAGE) ruff format .

format-check:
	$(DOCKER_RUN) $(DEV_IMAGE) ruff format --check .

lint: format-check
	$(DOCKER_RUN) $(DEV_IMAGE) ruff check .

.PHONY: lint-shell
lint-shell:
	git ls-files -z -- '*.sh' benchmarks/bin/benchmark-trtvideo | \
		xargs -0 $(DOCKER_RUN) $(DEV_IMAGE) shellcheck --

typecheck: typecheck-mypy typecheck-ty typecheck-contracts

typecheck-mypy:
	$(DOCKER_RUN) $(DEV_IMAGE) mypy

typecheck-ty:
	$(DOCKER_RUN) $(DEV_IMAGE) ty check

typecheck-contracts:
	$(DOCKER_RUN) $(DEV_IMAGE) python3 -m pytest tests/typing

typecheck-runtime:
	$(DOCKER_RUN) $(TYPECHECK_RUNTIME_IMAGE) python3 -c \
		'from importlib.metadata import version; import sys; print("\n".join(f"{name}=={version(name)}" for name in sys.argv[1:]))' \
		tensorrt cuda-bindings cvcuda-cu13 pynvvideocodec torch torchvision onnx \
		onnxscript onnxruntime onnxconverter-common spandrel nvtx nvidia-ml-py mypy ty
	$(MAKE) -k typecheck DEV_IMAGE="$(TYPECHECK_RUNTIME_IMAGE)"
	$(DOCKER_RUN) $(TYPECHECK_RUNTIME_IMAGE) python3 -m mypy.stubtest \
		--mypy-config-file pyproject.toml --ignore-missing-stub --ignore-disjoint-bases \
		--allowlist stubs/cuda/stubtest-allowlist.txt \
		cuda.bindings.driver cuda.bindings.runtime cuda.bindings.nvrtc

compile:
	$(DOCKER_RUN) $(DEV_IMAGE) python3 -m compileall -q src/trtvideo benchmarks tests
	$(DOCKER_RUN) $(DEV_IMAGE) python3 -m py_compile \
		benchmarks/vstrt/upscale.vpy

test:
	$(DOCKER_RUN) $(DEV_IMAGE) python3 -m pytest tests/typing tests/unit tests/integration

test-unit:
	$(DOCKER_RUN) $(DEV_IMAGE) python3 -m pytest tests/unit

.PHONY: test-integration
test-integration:
	$(DOCKER_RUN) $(DEV_IMAGE) python3 -m pytest tests/integration

test-media-integration:
	$(DOCKER_RUN) $(DEV_IMAGE) python3 -m pytest -m docker tests/integration

test-export-integration:
	$(DOCKER_RUN) $(TYPECHECK_RUNTIME_IMAGE) python3 -m pytest tests/model_tools

test-release-gpu:
	bash tests/gpu/release-smoke.sh "$(IMAGE)" "$(MODEL_TOOLS_IMAGE)"

define cli_help_check
	@if output="$$( $(DOCKER_RUN) $(DEV_IMAGE) $(1) --help 2>&1 )"; then \
		printf 'PASS %s\n' '$(1) --help'; \
	else \
		status=$$?; \
		printf 'FAIL %s (exit %s)\n' '$(1) --help' "$$status" >&2; \
		printf '%s\n' "$$output" >&2; \
		exit "$$status"; \
	fi
endef

cli-smoke:
	$(call cli_help_check,trtvideo)
	$(call cli_help_check,trtvideo demo)
	$(call cli_help_check,trtvideo doctor)
	$(call cli_help_check,trtvideo compatibility-check)
	$(call cli_help_check,trtvideo compatibility-report)
	$(call cli_help_check,benchmark-trtvideo)
	$(call cli_help_check,export-onnx)
	$(call cli_help_check,prepare-onnx)
	$(call cli_help_check,prepare-compatibility-input)
	$(call cli_help_check,build-engine)

check: lint lint-shell typecheck-mypy typecheck-ty compile test cli-smoke figures-check

shell:
	$(DOCKER_RUN) -it $(DEV_IMAGE) bash
