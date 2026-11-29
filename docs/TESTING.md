# Testing

The main development checks run through the lightweight Docker image defined in
`docker/checks.Dockerfile`. The local host does not need TensorRT,
PyNvVideoCodec, CV-CUDA, or a compatible Python runtime for `make check`.
Native package acceptance is a separate test on a Linux GPU host.

## Layers

### Unit

Fast pure-Python tests without GPU or runtime dependencies:

```bash
make build-dev
make test-unit
```

Unit tests must not import TensorRT, CV-CUDA, or PyNvVideoCodec.

The production reporting contract is kept in this layer: tests cover versioned
completion/progress serialization, wall-window ETA calculations, timing-scope
separation, CLI mapping, and rejection of colliding output destinations without
importing the GPU runtime.

Tests are grouped by the subsystem under test:

```text
tests/unit/trtvideo/    # CLI, video helpers, and model/engine tooling
tests/unit/benchmarks/  # benchmark runners, manifests, validation, and campaigns
```

Both groups remain unit tests. Hardware acceptance tests live in `tests/gpu/`;
performance measurements live in `benchmarks/`.

Host benchmark command smoke tests use Python `-S` with the checkout's `src/`
on `PYTHONPATH`, disabling installed site-packages so the checks image cannot
mask undeclared host dependencies.

### Media Integration

The checks image also runs a GPU-free FFmpeg integration test:

```bash
make test-media-integration
```

It creates a synthetic MKV with two audio tracks, a subtitle, chapters, global
metadata, and an attachment. The test applies the shared output mapping,
validates every preserved stream with `ffprobe`, and fully decodes video plus
both audio tracks. A separate case confirms that MP4 preflight rejects source
streams that cannot be copied into MP4.
MKV, MP4 and MOV fixtures also check language, track names and dispositions
on the remuxed file. Negative cases cover conflicting names and an `original`
flag silently dropped by the MP4 muxer. The GPU timeline smoke checks video
language and handler name on both full and truncated outputs.

### CLI/Docker Smoke

The non-GPU checks image validates Docker entrypoints. `benchmark-trtvideo` is
copied into this image only for test parity with the benchmark target; it is not
installed as a production project script.

`make cli-smoke` (also part of `make check`) prints one `PASS` line per
successful command. On failure it prints the command, exit code, and captured
stdout/stderr, then stops. Run an individual command below to view its full help.

```bash
docker run --rm trtvideo:dev trtvideo --help
docker run --rm trtvideo:dev trtvideo demo --help
docker run --rm trtvideo:dev trtvideo doctor --help
docker run --rm trtvideo:dev trtvideo compatibility-check --help
docker run --rm trtvideo:dev trtvideo compatibility-report --help
docker run --rm trtvideo:dev benchmark-trtvideo --help
docker run --rm trtvideo:dev export-onnx --help
docker run --rm trtvideo:dev prepare-onnx --help
docker run --rm trtvideo:dev prepare-compatibility-input --help
docker run --rm trtvideo:dev build-engine --help
```

Unit coverage for `compatibility-check` verifies checkpoint, static ONNX,
dynamic ONNX, custom-input, scale-error, dry-run, heartbeat, partial-cleanup,
context-mismatch, and artifact-invalidation paths without importing GPU runtime
libraries. The media integration layer exercises the shared FFmpeg fixture
command, so changes cannot silently diverge from `make demo`.

### GPU Smoke

For the native path, build the sdist and wheel with
`bash .github/scripts/build-python-dist.sh /tmp/trtvideo-dist` (empty destination).
Run `bash .github/scripts/test-native-dist.sh /tmp/trtvideo-dist` on the native
Linux GPU host. It installs the wheel with the `gpu` extra in a fresh Python
3.12 venv outside the checkout, checks the installed doctor, builds a small
static ONNX, processes eight frames and probes the resulting MP4. Set
`RUNNER_TEMP` to a directory on disk if `/tmp` is a small tmpfs.
Separately install the wheel's `demo` extra with CPU PyTorch and run the full demo
twice in the same clean workspace. Both reports must be valid; the second run
must reuse the engine and work without downloads. Never reuse a Docker engine
or timing cache for this check.

To test the TensorRT memory layout without video codecs or model downloads,
use the production image on a GPU host:

```bash
docker run --rm --gpus all -v "$PWD/tests/gpu:/checks:ro" \
  trtvideo:latest python3 -B /checks/check_binding_strides.py -v
```

The test builds temporary identity engines for 854x480 and 1280x480, copies a
known pattern respecting the actual buffer pitches, and requires an exact match
before encoding. FP32, true FP16, and mixed input/output types must all pass on
the production image; a non-linear HWC output must be rejected. This test is
separate from the GPU-free `make check` gate.

`tests/gpu/check_sdr_color.py` uses the same production-image command as
`check_binding_strides.py`. It checks the actual RGB model input against
independent color patches and probes H.264/HEVC container and bitstream tags.

The self-contained manual GPU smoke test is:

```bash
make demo
```

This builds the local `model-tools` target and invokes `trtvideo demo`.
To test the packaged command without mounting the checkout, run this from
an empty, writable host directory:

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" --workdir /work trtvideo:model-tools trtvideo demo
```

Repeat with `--network none` before the image name to check offline cache reuse.
Both entry points use pinned RealESRGAN
weights and a verified five-second, 120-frame excerpt of the CC BY-SA 4.0
`Jacqueville beach in may 2026 (0)` live-action source. The prepared input and
validated result use browser- and desktop-friendly H.264/AAC MP4 containers.
The workflow covers model export, FP16 conversion, TensorRT engine build,
NVDEC/CV-CUDA/TensorRT/NVENC processing, mux, full decode, frame/timestamp/color
validation, relative input/output chroma-retention checking, and preservation
of source audio with an audible-signal threshold. Rich-container preservation
remains covered independently by the media integration tests. Model export
first compares a small
deterministic source-model probe between FP32 PyTorch and ONNX Runtime CPU and
retains the evidence beside the ONNX. Generated artifacts are cached in
`.demo/`; the prepared input sidecar binds its source hash and complete FFmpeg
command. Use `trtvideo demo --force` or `make demo DEMO_FORCE=1` to rebuild
generated artifacts.

Validate that:

- the output file exists;
- the resolution matches the scale factor;
- duration and frame count are close to the expected values;
- `pix_fmt` and color tags are correct;
- frames are not empty and the video does not freeze on the first frame.

The GPU-free media integration test runs the exact demo preparation command
against a deterministic broadband-audio fixture. A source-relative SI-SDR
threshold guards the pinned audio transcode without adding comparative quality
analysis to the demo runtime. Engine build and inference still require a GPU
host.

Before releasing the compatibility workflow, run one complete checkpoint case
on a GPU host, interrupt it after a successful engine build, and confirm that
`--resume` reruns `doctor`, skips verified stages, and completes the smoke/report
steps. Also run an existing static ONNX case in the production image and a
dynamic ONNX case with `--scale` in model-tools. These are acceptance checks,
not regular CI jobs.

### Benchmark

The report-first layer writes suite/run JSON, child logs, and raw NVML samples
without hard-coded FPS thresholds. Thresholds may be introduced only after
baselines have been collected for a specific GPU, TensorRT version, model, and
resolution.

Canonical benchmark assets are prepared and verified without a GPU:

```bash
make -C benchmarks prepare
make -C benchmarks verify
```

Preparation runs export conformance once per checkpoint, before engine builds.
The cached evidence is bound to the inferred scale, source SHA256, exporter
contract, tool versions, and generated FP32 ONNX hashes; verification rejects a
missing or stale report. It never runs inside a timed suite, tuned candidate, or
campaign round.

`prepare` downloads large ignored assets and is therefore excluded from the
regular quality gate. Pure-Python workload-manifest and preparation-command
contracts are covered by unit tests.

On a GPU host, first run a short runner and validation smoke test:

```bash
make -C benchmarks build
make -C benchmarks run-project \
  VARIANT=720p \
  ENGINE=models/benchmarks/realesrgan-x2plus/engines/realesrgan_x2plus_720p.engine \
  ARGS="--runs 1 --extra-runs 0 --frames 120 --warmup-frames 24 --idle-seconds 0"
```

Competitor Docker images, dry runs, and GPU acceptance commands are documented
in `benchmarks/GPU_RUNBOOK.md`. The normal GPU entrypoint is
`benchmarks/bin/run-benchmark.sh <goal>`; unit tests validate complete matrix
planning and revision-bound resume without a GPU. Make targets remain the
low-level test and troubleshooting interface. `project` is a project-only
regression measurement; only the rotated `comparative` or validated `tuned`
workflow can produce a competitor claim. A valid run must pass full decode,
media/timestamp validation, and NVML validity checks. `nvidia-ml-py` is
installed only in the optional `trtvideo:benchmark` image and is not
part of the production runtime.

The one-off `profile-nsight` diagnostic is also GPU-only, but it is not a
performance test: profiler overhead invalidates its FPS. Unit tests cover
command generation and opt-in NVTX behavior; GPU acceptance requires a valid
`.nsys-rep`, CLI stats reports, GPU video trace support, and a fully validated
120-frame output.

## Quality Gate

The minimum Docker gate for Python changes is:

```bash
make build-dev
make check
```

`make format` applies Ruff import sorting and Black-compatible formatting.
`make lint` checks both formatting and Ruff lint rules without changing files.
The opt-in end-to-end timestamp regression builds a small TensorRT engine and
generates its own inputs. It checks every video PTS and copied audio packet,
H.264/HEVC, VFR and fractional CFR, nonzero start, frame limits and full decode.
Two finite Matroska fixtures omit the video frame count and stream duration;
one also omits the container duration. The GPU test checks both EOF (including
the longer audio track) and a frame limit immediately before a VFR gap:

```bash
docker run --rm --gpus all -v "$PWD/tests/gpu:/checks:ro" trtvideo:latest \
  python3 -B /checks/check_video_timestamps.py -v
```

To check ONNX provenance on a GPU, use a clean model-tools build. The test
generates a 120-frame clip and models locally, checks direct and prepared
external-weight builds, and verifies that changing just the weights blocks
resume. No network or downloaded weights are needed:

```bash
docker run --rm --network none --gpus all -v "$PWD/tests/gpu:/checks:ro" trtvideo:model-tools \
  python3 -B /checks/check_onnx_provenance.py -v
```

`make typecheck` runs both mypy and [ty](https://docs.astral.sh/ty/) over
`src/trtvideo` and `benchmarks`. Use `make typecheck-mypy` or
`make typecheck-ty` to run either checker separately in the development image.
ty is version-pinned in the dev dependencies; both tools are required gates,
not advisory checks. ty allows unresolved imports only for the explicitly listed
GPU/model-export dependencies absent from the lightweight checks image; missing
project imports remain errors. Its configuration does not reuse mypy's
`type: ignore` suppressions.
`make figures-check` regenerates benchmark SVGs in a temporary directory and
requires byte-for-byte equality with the committed figures.

`make check` does not rebuild the development image automatically. After
changes to dependencies in `pyproject.toml`/`uv.lock` or to
`docker/checks.Dockerfile`, run `make build-dev` first. A metadata-only project
version change does not require an image rebuild.

GitHub Actions builds the same checks image for pull requests and pushes to
`main`, then reports Ruff, mypy, ty, compileall, unit tests, media integration tests,
CLI smoke, and benchmark-figure drift as separate steps. A separate workflow
runs BuildKit static validation for the production Dockerfile without
downloading the 26 GB runtime image. PR checks do not require a GPU.

### Release Acceptance

On a trusted NVIDIA host with working NVDEC and NVENC, use a clean checkout
to rehearse the release gate. The test target consumes existing images and
never builds them or publishes tags:

```bash
make build build-model-tools IMAGE=trtvideo:release-qa MODEL_TOOLS_IMAGE=trtvideo:release-qa-tools
make test-release-gpu IMAGE=trtvideo:release-qa MODEL_TOOLS_IMAGE=trtvideo:release-qa-tools
```

Only the test scripts are mounted, read-only. Production must pass the binding,
color and video timeline tests; model-tools must pass the static and dynamic
external-weight compatibility workflows. The containers run offline on device 0,
without registry credentials, the Docker socket, or a source-code override.

A published GitHub release uses one trusted `trtvideo-release` GPU runner. Each
package gets a signed, resumable `candidate-<run_id>`. Both exact digests must
pass the packaging checks, anonymous pulls and GPU gate before either package
gets version or commit tags. Only the current stable GitHub release updates
`latest`, after both sets of immutable tags have been verified in the registry.
See the Actions summary for the digests, GPU, driver and test outcome.

The two registry packages cannot be updated atomically. If publication is
interrupted, rerun the **same** Actions run on a trusted GPU runner. It rechecks
signed candidates, reruns the gate and finishes missing tags without rebuilding
the verified images. A conflicting version/commit tag is an error, not an
instruction to overwrite it. To exercise failure and retry without a GitHub
release or GHCR access, run `python3 tests/release/check_promotion.py -v` on a
Linux Docker host with Buildx and Make. This uses a disposable loopback registry
and tiny image indexes; it does not replace the GPU check.

### PyPI Publication

Starting with the next stable public GitHub release, the same workflow builds
the wheel and sdist once on a GitHub-hosted runner. The release tag must match
`vMAJOR.MINOR.PATCH` and the project version. The existing GPU job installs
the candidate wheel from that immutable Actions artifact before promoting the
Docker images. The host needs the [native prerequisites](../README.md#native-linux-with-uv)
and a disk-backed runner temp directory; uv provisions Python 3.12 if needed.
A separate GitHub-hosted job downloads the same artifact by ID, verifies its
digest and publishes both files without rebuilding. PRs, branch pushes and
prereleases never publish to PyPI. To retry a transient failure, rerun the
failed jobs in the same release run while its artifact is retained (14 days).

The one-time [PyPI Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
for `trtvideo` uses GitHub owner `egor-fedorov`, repository `trtvideo`, workflow
filename `release.yml` and environment `pypi`. Use that exact GitHub Environment
name; no secrets or variables are needed. Only the publishing job uses this
environment and requests a short-lived PyPI credential via OIDC. For additional
protection, restrict the environment's deployment tags to `v*`.
