# Contributing

Docker is the reference for development checks, benchmark results and model
compatibility reports. Native Linux inference and demo installs are also
supported; see the [installation instructions](README.md#native-linux-with-uv).

## Report An Issue

Use the structured GitHub issue forms and include the exact command, complete
error output, and repository revision or release. For Docker, include the
image reference or digest; for native, give the installation command, extra
and Python version. For GPU problems, include the card, driver and TensorRT
version. For output-contract problems, include
relevant `ffprobe` output. Do not upload private media, proprietary model
weights, credentials, hostnames, or GPU UUIDs.

Security vulnerabilities must not be filed as public issues. Follow
[`SECURITY.md`](SECURITY.md) instead.

## Report Model Compatibility

Run the [one-command compatibility check](docs/MODEL_CONTRACT.md#one-command-compatibility-check)
and submit the generated Markdown as an issue. The guide includes the Docker
and `gh issue create` commands. If the run failed, use the
[model compatibility form](https://github.com/egor-fedorov/trtvideo/issues/new?template=model_compatibility.yml)
and identify the failing step. Do not upload proprietary weights or private
media. The reporter does not need to open a matrix PR.

The maintainer triages the issue as follows:

1. Check provenance, license, immutable identity, tensor contract, commands,
   generated evidence, environment, and complete output validation.
2. Request missing or inconsistent evidence and apply the `question` label while
   the report is incomplete.
3. For a reproducible successful report, apply `community-reported`, open a
   focused documentation pull request that adds the matrix row with the issue as
   evidence, and close the issue after that pull request merges.
4. For a failed or incompatible experiment, record the reviewed outcome and
   close the issue without adding a matrix row.

An issue does not automatically make a model `validated`. A reproducible
successful report may be listed as `community-reported`; `validated` requires
published inference and product-output quality evidence.

## Where To Change Code

| To change | Start here | Relevant test |
|---|---|---|
| A processing option | [CLI arguments](src/trtvideo/cli/process.py) and [pipeline config](src/trtvideo/pipelines/config.py) | [CLI tests](tests/unit/trtvideo/test_process_cli.py) |
| SDR routing and conversion | [Pipeline](src/trtvideo/pipelines/nvcodec.py), [selector and fused path](src/trtvideo/video/nvcodec/sdr_processor.py), [CV-CUDA path](src/trtvideo/video/nvcodec/frame_processor.py) | [Routing tests](tests/unit/trtvideo/test_fused_sdr.py) and [CV-CUDA tests](tests/unit/trtvideo/test_cvcuda_processor.py) |
| GPU color kernels | [NVRTC module](src/trtvideo/video/nvcodec/kernel_module.py), [BT.709 SDR](src/trtvideo/video/nvcodec/sdr_bt709.cu), [P010 HDR](src/trtvideo/video/nvcodec/p010.cu) | [SDR](tests/gpu/check_sdr_color.py) and [HDR](tests/gpu/check_hdr_color.py) GPU checks |
| A model compatibility step | [Compatibility workflow](src/trtvideo/compatibility/workflow.py) | [Workflow tests](tests/unit/trtvideo/test_compatibility_workflow.py) |
| A benchmark workflow step | [Benchmark orchestrator](benchmarks/scripts/workflow/orchestrator.py) | [Benchmark workflow tests](tests/unit/benchmarks/workflow/test_workflow.py) |

## Development Workflow

Build the lightweight checks image and run the complete gate before submitting
Python changes:

```bash
make build-dev
make check
```

`make check` covers Ruff, formatting, ShellCheck, mypy, ty, compileall, unit
and GPU-free integration tests, CLI smoke tests, and generated benchmark-figure drift. Test
layers and GPU acceptance criteria are documented in
[`docs/TESTING.md`](docs/TESTING.md).

Use `make format` to apply repository formatting. Unit tests must remain pure
Python and must not import TensorRT, CV-CUDA, or PyNvVideoCodec.

To run a single test from the checkout, pass its pytest node ID inside the
same checks image. For example:

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/app/src \
  -v "$PWD:/app" trtvideo:dev python3 -m pytest \
  tests/integration/test_engine_precision.py::test_non_tensor_and_unset_onnx_values_have_no_tensor_element_type
```

## GPU And Benchmark Changes

- Run a short `--max-frames` or benchmark smoke test before a full GPU run.
- For color, encoding, mux, or media-preservation changes, validate frame count,
  timestamps, full decode, pixel format, color tags, bitrate, duration, and
  preserved streams.
- State the GPU, driver, image revision, commands, and checks used in the pull
  request. State explicitly when GPU verification was unavailable.
- Do not turn ad hoc measurements into performance claims. Comparative evidence
  must follow [`benchmarks/methodology.md`](benchmarks/methodology.md) from a
  clean revision and pass its quality gates.
- Do not commit models, videos, TensorRT engines, or large raw benchmark
  artifacts. Only compact privacy-reviewed publications belong under
  `benchmarks/results/`.

## Documentation And Pull Requests

Keep each pull request focused and explain the behavior change, test coverage,
and remaining risks. Use short-lived topic branches; GitHub automatically
deletes their remote head branches after merge. Update the canonical document
when behavior changes:

- `README.md` for public workflows and CLI usage;
- `docs/ARCHITECTURE.md` for runtime architecture;
- `docs/MODEL_CONTRACT.md` for supported model and compatibility evidence;
- `docs/TESTING.md` for test contracts;
- `docs/LICENSING.md` and `THIRD_PARTY_NOTICES.md` when the distributed image or
  its dependency boundary changes;
- `docs/CHANGES.md` for notable release-facing changes;
- `docs/PERFORMANCE_LOG.md` only when a comparable measurement exists.

The `Unreleased` changelog describes the net change from the latest release,
not intermediate implementation history.
