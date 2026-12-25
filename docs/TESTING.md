# Testing

The main development checks run through the lightweight Docker image defined in
`docker/checks.Dockerfile`. The local host does not need TensorRT,
PyNvVideoCodec, CV-CUDA, or a compatible Python runtime for `make check`.
Native package acceptance is a separate test on a Linux GPU host.

`make test` runs the typing contracts, unit tests and GPU-free integration
tests in one pytest session. It prints a line per test file and a final count
and elapsed time. `make check` uses that same session; use `time make check` to
also time lint, type checking, compilation and the remaining checks.

## Layers

### Unit

Fast pure-Python tests without GPU or runtime dependencies:

```bash
make build-dev
make test-unit
```

Unit tests must not import TensorRT, CV-CUDA, or PyNvVideoCodec. The
`NvcodecPipeline` orchestration tests check import without site-packages,
processor and encoder selection for SDR, HDR preservation and tonemapping,
and rollback when processing and cleanup both fail. HDR adapter tests check
decoder readiness and surface byte strides before native kernels read a frame.
Track tests pass encoded packets through the HDR rewrite into a recording muxer
and check timestamps, durations, keyframe flags and failures during finalization.
They do not validate pixel values, GPU synchronization itself or a real container
trailer; those require the [GPU smoke tests](#gpu-smoke).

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

Run all GPU-free integration tests with `make test-integration`. This includes
reading precision metadata from real ONNX files (including FP32 bindings with
FP16 weights and non-tensor value info). To run only the FFmpeg tests:

```bash
make test-media-integration
```

CI runs the media cases on both Debian with FFmpeg 5.1 (the checks image)
and Ubuntu 24.04 with FFmpeg 6.1 (the production version family). This exercises
both the legacy rotation path and the `-display_rotation` option.

The suite creates a synthetic MKV with two audio tracks, a subtitle, chapters, global
metadata, and an attachment. The test applies the shared output mapping,
validates every preserved stream with `ffprobe`, and fully decodes video plus
both audio tracks. A separate case confirms that MP4 preflight rejects source
streams that cannot be copied into MP4.
MKV, MP4 and MOV fixtures also check language, track names and dispositions
on the remuxed file. Negative cases cover conflicting names and an `original`
flag silently dropped by the MP4 muxer. The GPU timeline smoke checks video
language and handler name on both full and truncated outputs.

### Export Integration

CPU tests against the real PyTorch, ONNXScript, and ONNX Runtime libraries run
separately from the lightweight checks image:

```bash
make build-typecheck-runtime
make test-export-integration
```

`tests/model_tools/` checks the pixel-unshuffle translation both in eager mode
and through the registered PyTorch ONNX exporter. Channel-distinct inputs must
match PyTorch exactly, and the exported graph must not use the incompatible
`SpaceToDepth` lowering. No GPU, model weights, or TensorRT engines are needed.
`make check` includes the export metadata round trip, shape specialization
and failed-publication tests in `tests/integration/`. CI additionally runs the
real exporter and FP16 converter with the CPU-only export extra. The preparation
tests execute FP32 and mixed-FP16 graphs in ONNX Runtime and compare the actual
dimensions with the declared output. Named and unnamed `Resize` cases exercise
all four FP32/FP16 binding pairs and check the values, not just the ONNX types.
To run that step natively:

```bash
uv run --python 3.12 --frozen --extra export python -m pytest tests/model_tools
```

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

### Demo asset availability

The **Demo assets** workflow runs monthly and on manual dispatch, not on
pushes, PRs or releases. It tests both upstream downloads independently in
a temporary directory using the demo's size and SHA-256 checks. No GPU,
model execution, checkout cache or artifact upload is involved. To run it
from the repository root with Python 3.12:

```bash
PYTHONPATH=src python3 -BS tests/release/check_demo_assets.py -v
```

Retry a network failure before changing a pin. For an unexpected digest,
verify the upstream file and its provenance rather than accepting new bytes.
An offline GPU host can [reuse verified originals](../README.md#demo-details).

### GPU Smoke

#### Native package

The wheel exposes the `trtvideo` CLI, not a supported typed Python API.
The `gpu` extra includes ONNX so the same install can run `build-engine`
as well as `process`. Processing an existing engine does not read the ONNX
model. Only `gpu`, `export` and `demo` are public extras. The repository
images use private dependency groups (`--group docker` and, for the benchmark
image, `--group benchmark`); neither group is in wheel metadata.

For the native path, build the sdist and wheel with
`bash .github/scripts/build-python-dist.sh /tmp/trtvideo-dist` (empty destination).
Run `bash .github/scripts/test-native-dist.sh /tmp/trtvideo-dist` on the native
Linux GPU host. It installs the wheel with the `gpu` extra in a fresh Python
3.12 venv outside the checkout, checks the installed doctor, builds a small
static ONNX and runs the same processing check as the production image. Each
wait policy runs in its own CLI process with the same engine and 17-frame
limit, crossing two decoder batch boundaries. The default must report
`auto`, the opt-in must report `blocking`, and both must use fused BT.709
FP32. The test probes each MP4 and compares packet timestamps and decoded
frame hashes. It is not a CPU or throughput benchmark. The same
venv must compile both packaged sources with NVRTC: `p010.cu` for the expected
HDR peak and average, and `sdr_bt709.cu` for neutral limited-range black.
The gate then adds `[demo]` (which includes `[export]`) to that same venv,
checks CPU torch/torchvision and dependency consistency, and repeats the
native CLI check. Set
`RUNNER_TEMP` to a directory on disk if `/tmp` is a small tmpfs.
To test a candidate wheel like an end user, start in an unrelated directory
and point `wheel` at the built file. Do not rely on the checkout's uv sources:

```bash
uv venv --python 3.12
wheel=/absolute/path/to/trtvideo-VERSION-py3-none-any.whl
uv pip install --no-config --python .venv/bin/python --torch-backend cpu "${wheel}[demo]"
.venv/bin/trtvideo --version
```

For checkpoint export alone, use `[export]` in place of `[demo]`; use
`[gpu,export]` to request both processing and export explicitly. Check each
in a fresh venv with `uv pip check --python .venv/bin/python` and run
`.venv/bin/python -I /path/to/trtvideo/.github/scripts/check-export-runtime.py`
to verify the CPU builds. The base CLI and `[gpu]` need no PyTorch index.

If using pip on Linux x86_64, install the required CPU builds in the same
Python 3.12 venv **first**.
The CPU index is needed only for that step; do not make it the default for
TensorRT or for the project:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu'
python -m pip install "${wheel}[demo]"
python -m pip check
```

These checks use local distributions. They do not establish whether the
package index will accept their metadata. Before publishing, follow the
[manual TestPyPI rehearsal](#manual-testpypi-rehearsal).

On the dedicated GPU, run the full demo
twice in the same clean workspace. Both reports must be valid; the second run
must reuse the engine and work without downloads. Never reuse a Docker engine
or timing cache for this check.

##### Restore a tested native environment

Stable [GitHub releases](https://github.com/egor-fedorov/trtvideo/releases)
include two optional constraints files for Linux x86_64 and Python 3.12.
Download the one matching your extra from the **same release** and check
its SHA-256 against `trtvideo-release.txt`. In a new directory, choose one
install command (example for 0.8.0):

```bash
uv venv --python 3.12
# Processing and engine building:
uv pip install --python .venv/bin/python -c trtvideo-gpu-constraints.txt 'trtvideo[gpu]==0.8.0'
# Or processing, export and demo:
uv pip install --python .venv/bin/python --torch-backend cpu -c trtvideo-demo-constraints.txt 'trtvideo[demo]==0.8.0'
.venv/bin/trtvideo doctor
```

These are the installed dependency versions at each GPU test, not the
checkout lock or a copy of the wheels. They do not pin the driver or FFmpeg,
replace the CPU PyTorch index, or guarantee that upstream files stay available.
To save both lists locally, pass a second directory to
`bash .github/scripts/test-native-dist.sh /tmp/trtvideo-dist /tmp/trtvideo-records`.

#### Runtime regression tests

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
separate from the GPU-free `make check` gate. The production release gate also
runs `check_engine_io_count.py`: a one-input/one-output ONNX must build, while
extra inputs or outputs must produce a diagnostic on stderr and no engine.

The CPU integration suite also generates SDR, HDR and timing inputs with
the same helpers as the GPU suites. The fixtures signal color on the frames
and in the encoder options, then check the source with ffprobe before
processing. A source tag mismatch is a fixture failure, not a GPU result.

`tests/gpu/check_sdr_color.py` uses the same production-image command as
`check_binding_strides.py`. In addition to color patches and H.264/HEVC
container and bitstream tags, it checks both SDR conversion boundaries. The
test feeds nominal-range NV12 samples to preprocessing and an unrelated RGB
pattern to postprocessing, so inverse mistakes cannot cancel. The CPU reference
uses FP64 [H.273 matrix coefficients](https://www.itu.int/rec/T-REC-H.273-202407-I/en)
and averages output chroma over each 2×2 block before quantization. It checks
rounded 8-bit codes within two levels for BT.601, BT.709 and BT.2020 NCL, full
and limited range, with both FP16 and FP32 bindings. It does not measure codec
loss or claim a bound for values outside the tested input range.
A vertical edge checks nearest-neighbor expansion for left and center siting
and distinguishes centered downsampling from a left-pixel sample. H.264 and
HEVC outputs are probed both in their containers and as elementary streams.
A separate full-range H.264 round trip checks native luma levels (0, 16, 128,
235 and 255) after encoding, alongside the output tags and packet timestamps.

The same suite explicitly selects the fused limited-BT.709/FP32 path
and checks that it was actually loaded. A 130x94 fixture with 256-byte input
row alignment must match CV-CUDA bit-for-bit at the FP32 model input and the
visible pre-encode Y/UV planes. A separate 17-frame decode crosses batch
boundaries without introducing a per-frame host wait. The native wheel smoke
also compiles its packaged SDR CUDA source and checks that black RGB produces
limited-range black NV12.

To run just the HDR suite the same way as the release gate, from the checkout:

```bash
docker run --rm --gpus all --network none -v "$PWD/tests/gpu:/checks:ro" -w /checks \
  trtvideo:latest python3 -B -m unittest -v check_hdr_color
```

The release GPU smoke test generates tiny PQ/HLG Main10 clips rather than
downloading HDR media. Identity FP32 and nearest-neighbour x2 FP16 engines
check native P010 against a CPU RGB reference before encoding, including
adjacent 10-bit values. A separate test injects nonuniform RGB directly into the
model output and compares every encoder sample against an FP64 reference (within
one code value). It checks that preserve keeps the source's full/limited range
and left/top-left chroma position, while tonemap always writes limited-range
left-sited BT.709. End-to-end assertions cover Main10 signalling, static
SEI, content-light levels from the decoded output, audio and VFR truncation.
A non-square-pixel fixture checks chroma location and SAR in both the final
MP4 and the extracted HEVC stream so container tags cannot mask a wrong SPS.
For both transfers the suite also compares the pre-model SDR tensor against
an independent double-precision reference and checks that H.264 and 8-bit HEVC
outputs do not retain HDR signalling. To check for host staging, capture
`nsys profile --trace=cuda,nvtx` with `TRTVIDEO_NVTX=1`: inspect the
`trtvideo.frame_loop` range, not initialization or the post-encode light readback.

The opt-in end-to-end timestamp regression builds a small TensorRT engine and
generates its own inputs. It checks every video PTS and copied audio packet,
H.264/HEVC, VFR and fractional CFR, nonzero start, frame limits and full decode.
Multi-GOP H.264 Matroska and stream-copy trimmed MP4 tests also compare every
output frame's luma to an independent software decode. They check the first
GOP, delayed frames, edit-list preroll, audio packet hashes and timestamps.
Trimmed H.264 and HEVC clips with B-frames exercise fractional frame rates
and cuts between frames. Run these through EOF as well as with a frame limit:
only EOF compares the last displayed packet with the stream duration.
An unavailable CUDA device must produce a CLI error without replacing an
existing video.
Where NVENC reports a minimum H.264 width above 128, the suite also checks
that a 128-pixel input fails with a CLI diagnostic and no partial output.
MP4 fixtures truncated at and inside a packet verify that premature EOF leaves
an existing output intact, while an earlier cut with a known next PTS succeeds.
Two finite Matroska fixtures omit the video frame count and stream duration;
one also omits the container duration. The GPU test checks both EOF (including
the longer audio track) and a frame limit immediately before a VFR gap:

```bash
docker run --rm --gpus all -v "$PWD/tests/gpu:/checks:ro" trtvideo:latest \
  python3 -B /checks/check_video_timestamps.py -v
```

To check ONNX provenance on a GPU, use a clean build. Both images support
direct builds from static ONNX with external weights. Only model-tools also
prepares a dynamic graph for FP16. The test generates a 120-frame clip and
models locally, starts with a missing parent directory and verifies that a
dry run creates nothing and changing just the weights blocks resume.
Model-tools also builds an unnamed `Shape` to `Resize` graph in quiet mode
and checks the TensorRT bindings and fused BT.709 SDR selection.
No network or downloaded weights are needed:

```bash
docker run --rm --network none --gpus all -v "$PWD/tests/gpu:/checks:ro" trtvideo:model-tools \
  python3 -B /checks/check_onnx_provenance.py -v
```

#### Demo and compatibility workflow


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
steps. This manual checkpoint test supplements the ONNX cases in
[release acceptance](#release-acceptance). PR CI runs without a GPU.

### Benchmark

The report-first layer writes suite/run JSON, child logs, and raw NVML samples
without hard-coded FPS thresholds. Thresholds may be introduced only after
baselines have been collected for a specific GPU, TensorRT version, model, and
resolution.

Canonical benchmark assets are prepared and verified without a GPU:

```bash
python3.12 -m benchmarks step build
python3.12 -m benchmarks step prepare
python3.12 -m benchmarks step verify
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
python3.12 -m benchmarks step build-project-engine --variant 720p
python3.12 -m benchmarks step run-trtvideo --variant 720p \
  --output-dir artefacts/benchmarks/manual-smoke/realesrgan-720p \
  -- --runs 1 --extra-runs 0 --frames 120 --warmup-frames 24 --idle-seconds 0 --skip-bitrate-validation
```

Only this short smoke skips average-bitrate validation. Canonical performance
and product-output runs keep it enabled.

Competitor Docker images, dry runs, and GPU acceptance commands are documented
in `benchmarks/GPU_RUNBOOK.md`. The normal GPU entrypoint is
`benchmarks/bin/run-benchmark.sh <goal>`; unit tests validate complete matrix
planning and revision-bound resume without a GPU. Individual Python CLI steps are the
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

#### Within-host SDR A/B

This diagnostic compares two SDR implementations in the **same clean checkout**.
It is not a competitor benchmark. Use a dedicated Linux host with one GPU,
FFmpeg and ffprobe, the prepared Madrid 720p assets, and an engine built
on this GPU with the native runtime (not the historical benchmark image).
From the checkout root:

```bash
uv run --locked --no-dev --extra gpu trtvideo build-engine \
  models/benchmarks/liveaction-span/onnx/liveaction_span_720p_fp16.onnx \
  -o artefacts/span-sdr.engine
uv run --locked --no-dev --extra gpu --group benchmark \
  python -m benchmarks.scripts.diagnostics.sdr_ab \
  --engine artefacts/span-sdr.engine --output-dir artefacts/sdr-ab
```

Commit any changes to the [scenario and thresholds](../benchmarks/scripts/diagnostics/sdr_ab.py)
**before** collecting data. Choose a new directory outside the checkout or
ignored by Git, such as `artefacts/sdr-ab`. The runner checks the resolved
destination and native package metadata before initializing NVML. Use the
native environment above, not an NGC image with system-installed libraries.

`protocol.json` records the revision, input, engine, source hashes and
environment before launch. Four alternating CV-CUDA/fused pairs use 17
frames with fresh CUDA caches (not cold OS caches). One 17-frame process
per arm then primes the shared cache for four alternating 1,000-frame pairs.
Each child runs the quiet CLI without profiling. The timer covers spawn
through exit, including lifecycle recording; packet counting and output
hashing are outside it.

Keep the protocol and all trial directories, including failures, **local**.
The protocol omits the GPU UUID. `module.txt` and `row.json` use the loaded
module's checkout-relative path. Review any summary before sharing it;
do not upload raw directories. Logs may contain host paths, and output
videos may contain licensed material.

`row.json` records the actual conversion, MP4 hash, duration and peak process
memory. `nvml.json` keeps raw timestamps, process bytes, foreign-process flags
and clock masks. At a nominal 20 ms interval, `max_gap_ms` covers the child
from spawn through exit. `max_memory_gap_ms` covers the first through last
VRAM readings for its PID. Missing PID readings before CUDA initialization
or after teardown are expected. Fewer than two readings, any missing reading
between them, or either gap over 100 ms invalidates the series. So do a wrong
backend, foreign GPU work, hardware or thermal slowdown, or inconsistent
output at a given length. A software power cap is reported but allowed.

Only a complete series produces `decision.json`. The gates are at least 1%
median paired FPS gain, at least three positive long pairs, a lower median
long-run peak process VRAM and at most 100 ms median short-run overhead.
For equal frame counts, paired FPS gain is
`100 * (control_ns - fused_ns) / fused_ns`. Compute deltas, signs, medians
and gate decisions from unrounded data. Round only for display.

#### Within-host CUDA wait A/B

Use the same dedicated host, Madrid clip and clean checkout as for the SDR
test. Supply two distinct native 720p x2 engines and their adjacent
`.engine.json` declarations. For example, with the SPAN engine from above:

```bash
uv run --locked --no-dev --extra gpu trtvideo build-engine \
  models/benchmarks/realesrgan-x2plus/onnx/realesrgan_x2plus_720p_fp16.onnx \
  -o artefacts/real-sdr.engine
uv run --locked --no-dev --extra gpu --group benchmark \
  python -m benchmarks.scripts.diagnostics.cuda_wait_ab \
  --span-engine artefacts/span-sdr.engine --realesrgan-engine artefacts/real-sdr.engine \
  --output-dir artefacts/cuda-wait-ab
```

The [wait protocol](../benchmarks/scripts/diagnostics/cuda_wait_ab.py) runs the
processing CLI in fresh processes. Only `--cuda-wait` varies: `blocking`
uses the blocking context policy and waits on the processing stream before
each fused SDR input. Both arms use direct TensorRT enqueue and the same
decoder batch fence. Leave `CUDA_LAUNCH_BLOCKING` unset. Both
models run 17-frame smoke checks in both modes to prime a shared CUDA cache.
Then four pairs per model alternate auto/blocking and blocking/auto, with
1,000 frames for SPAN and 120 for RealESRGAN. CPU cores are child-tree user
plus system seconds divided by process wall seconds, including startup and
exit. The parent and post-exit FFmpeg checks are excluded.

Each child must use fused BT.709 FP32 and return the expected scheduling bits
from the current CUDA context. Require the same NVML coverage as above, full
decode, valid SDR tags and timing, 12 Mbps within 10% on long runs and identical
MP4 hashes per model and length. Retain all evidence locally. An invalid series
exits 2 without a decision. A complete series writes `decision.json`: for each
model require at least 0.2 logical cores saved by median paired difference,
lower CPU use in at least three pairs, and at most 3% median paired FPS loss.
Exit 0 means both models met those targets; exit 1 means at least one missed
them. This evaluates the opt-in policy, not a change to the default or the
published comparative results.
These are engineering criteria for this workload, not significance tests.

To reproduce the [three-arm experiment](PERFORMANCE_LOG.md#2026-12-25---per-frame-waits-on-fused-sdr),
use the [protocol at `6960fc4`](https://github.com/egor-fedorov/trtvideo/blob/6960fc49c96068661deb12555f721f00a9dded14/docs/TESTING.md#per-frame-wait-experiment)
in a clean checkout of that revision. Its diagnostic-only `--frame-wait`
compared the prototype with `auto` and the earlier context-only `blocking`.
The current CLI already includes the extra wait in `blocking`.

## Quality Gate

The minimum Docker gate for Python changes is:

```bash
make build-dev
make check
```

`make format` applies Ruff import sorting and Black-compatible formatting.
`make lint` checks both formatting and Ruff lint rules without changing files.
`make lint-shell` runs ShellCheck from the checks image on tracked shell
scripts, including the extensionless benchmark entry point.

`make typecheck` runs both mypy and [ty](https://docs.astral.sh/ty/) over
`src/trtvideo` and `benchmarks`. Use `make typecheck-mypy` or
`make typecheck-ty` to run either checker separately in the development image.
ty is version-pinned in the dev dependencies; both tools are required gates,
not advisory checks. Both use the local [native API declarations](../stubs/README.md)
for CUDA bindings, TensorRT, CV-CUDA, and PyNvVideoCodec. ty allows unresolved
imports only for the remaining explicitly listed optional dependencies absent
from the lightweight checks image; missing project imports remain errors. Its
configuration does not reuse mypy's `type: ignore` suppressions.

`make typecheck-contracts` runs static positive and negative probes through both
checkers. The positive probes assert concrete types across the production frame
path, including NV12 frames, the SDR backend selector, `KernelModule` and
NVRTC CUBIN buffers. Negative probes cover representative project/native
boundaries, not every SDK argument. Each intentionally invalid call must
fail, not just produce a nonzero exit code for the whole file. These tests
live in `tests/typing/`, never
execute native libraries, and run as part of `make typecheck`, `make check`, the
full-dependency audit, and CI.

The runtime, production pipeline, CV-CUDA and fused SDR processors
(`frame_processor.py`, `sdr_processor.py`), shared CUDA module loader
(`kernel_module.py`), HDR processor and kernels, HDR and timestamped output
tracks, engine builder, and profiler also enable stricter
mypy rules: missing function annotations, bare generics,
explicit `Any`, and returning `Any` from typed functions are errors. The builder
keeps native imports lazy, so CLI help and pure-Python tests still work without
TensorRT. The profiler's reusable event tuple and summary fields retain their types;
quality capture keeps CUDA pointers, copy calls, and FP16/FP32 host arrays typed.
`make figures-check` first verifies the [publication indexes](../benchmarks/README.md)
against both JSON files for every hardware directory, including diagnostics
not used in the plots. Only then does it regenerate SVGs in a temporary
directory and require byte-for-byte equality with the committed figures.
An explicit `--results-dir` without `--check` or `--all` can still render
a standalone `tuned.json` preview when no index exists.

`make check` does not rebuild the development image automatically. After
changes to dependencies in `pyproject.toml`/`uv.lock` or to
`docker/checks.Dockerfile`, run `make build-dev` first. A metadata-only project
version change does not require an image rebuild. The checks image pins its
Python and uv bases by registry index digest. When refreshing either base,
verify the tag and its index digest with `docker buildx imagetools inspect`
and rebuild. The root Dockerfile uses the same pinned uv image for
production, model-tools and project benchmarks; update both uv pins together.
Edits to tests, stubs or benchmark scripts should leave its
project installation layer cached.

For production, model-tools and benchmark images, a change to `src/` should
reinstall only the project, not the locked dependencies. To check this, build
the same target twice with `docker build --progress=plain` and inspect the
dependency `RUN` steps for `CACHED`. Changing only `BUILD_DATE` or `VCS_REF`
should update image metadata without rerunning even the project installation.

The development targets run as the invoking user's UID/GID with a writable
container home. Tool caches and bytecode created in the checkout should be
writable by that user and leave `git status --porcelain` unchanged. If older
Docker runs left root-owned caches, fix ownership of the affected cache
directories (including affected `__pycache__` directories) or use a fresh
checkout. Do not run `sudo make check` or change permissions on the whole repository.

On pull requests and pushes to `main`, both CI jobs run
`uv lock --check --python 3.12` with the pinned uv before building anything.
Run the same command after changing dependency constraints or the project
version. A frozen export alone uses the existing lock without checking it
against `pyproject.toml`. The Docker dependency layers still use frozen exports.

The `checks` job builds the same image
and runs Ruff, ShellCheck, mypy, ty, the native API typing contracts, compileall, unit and
GPU-free integration tests, CLI smoke and benchmark-figure checks. It also
rehearses release promotion on the runner host, without GHCR credentials.
The `python-package` job installs the wheel and the source tarball separately
in fresh Python 3.12 environments outside the checkout. Both base installs
must expose the CLIs, report the missing demo extra, and include the license
and both CUDA kernel sources (`p010.cu` and `sdr_bt709.cu`). Only the sdist
needs a build backend.
A separate workflow runs `make check-dockerfiles`: BuildKit checks the root,
development, TAS and vs-mlrt Dockerfiles using image metadata, without
building GPU images. For vs-mlrt, the static check substitutes the pinned
benchmark TensorRT base for the locally built benchmark image. It does not
test the plugin ABI or run the pipeline. PR checks do not require a GPU.

### Historical Benchmark ABI

Before a new campaign, or after updating the lock or benchmark base, run
`make check-benchmark-abi` on a GPU host. It rebuilds the project benchmark
image using `benchmarks/docker/base-image.txt` under a separate local tag,
checks the embedded lock against the checkout and the installed CUDA bindings
against that lock, then runs doctor and two synthetic H.264 round trips through
NVDEC, TensorRT and NVENC. The lifecycle must report CV-CUDA for full range
and fused conversion with an NVRTC version for limited BT.709 FP32. Both
check luma levels, color tags, frame counts, bitrate, duration and timestamps.
No model downloads, existing engines or
idle RTX 4090 are required. This is a functional check, not a timing run or
an ABI test for TAS or the vs-mlrt plugin.

In Actions, manually dispatch **Benchmark runtime ABI smoke** on the default
branch with a trusted ephemeral `trtvideo-benchmark` GPU runner available.
Use a runner isolated from PR code and release credentials; the label routes
the job, it is not an access control. The job does not push images and does
not run automatically on pull requests. The smoke container has no network;
if BuildKit cannot reach package indexes through its bridge, only the local
build can be retried with `BENCHMARK_BUILD_NETWORK=host make check-benchmark-abi`.

### Full-Dependency Type Audit

To run both type checkers with the installed runtime, export, and benchmark
libraries instead of the lightweight environment:

```bash
make build-typecheck-runtime
make typecheck-runtime
```

The build uses the root Dockerfile's `benchmark` target with `INSTALL_DEV=1`
and the same frozen dependency lock. It writes a separate
`trtvideo:typecheck-runtime` image without replacing production or benchmark
tags. Override `TYPECHECK_RUNTIME_IMAGE` on both commands to use another tag.
The checks read the current checkout; rebuild the image after Dockerfile,
base-image, or dependency changes. Neither the build nor the audit needs GPU
access. Runtime driver readiness is still checked separately with `trtvideo doctor`.

The audit first requires the full dependency set to be installed and prints its
versions. It then runs both checkers with the existing project configuration,
even if one fails, and preserves a nonzero exit status on failure. After the
static checks pass, `mypy.stubtest` compares the declared CUDA API against the
installed driver, runtime and NVRTC modules. This is an opt-in diagnostic,
not part of `make check` or the lightweight CI gate.

The local stubs describe the subset and buffer contracts used by the
production pipeline. They are not copies of complete vendor SDKs; see the
[sources and coverage](../stubs/README.md) for what each wheel actually supplies.
Core tensors, streams, CUDA event results, decoder frames, and
timestamped NVENC packets retain their types through the frame path. TensorRT network,
parser, builder config, optimization profiles, timing cache, and serialized
buffers are covered as well. Native callables are bound directly where needed,
instead of passing modules through attributes that mypy treats as untyped
`ModuleType` objects. Real typed dependencies such as PyTorch and ONNXScript
are still checked against their installed declarations, not replaced with
project stubs.

This is not complete strict typing of the repository: environment discovery in
`doctor`, export tooling, and some benchmark/JSON adapters still use `Any`. Nor
does a green audit prove that a stub matches an updated native binary: check the
declarations against the installed API whenever those dependencies change.
Shape, dtype, color, ownership, and synchronization correctness still require
unit and GPU tests; static typing does not prove them.

The ONNXScript translator uses narrowly scoped `INT64` casts for automatically
promoted index literals and integer constants whose dtype is absent from the
generic operator signature. Casts do not change execution or graph operations;
`make test-export-integration` checks the real eager and export paths on CPU.

### Release Acceptance

On a trusted NVIDIA host with working NVDEC and NVENC, use a clean checkout
to rehearse the release gate. The test target consumes existing images and
never builds them or publishes tags:

```bash
make build build-model-tools IMAGE=trtvideo:release-qa MODEL_TOOLS_IMAGE=trtvideo:release-qa-tools
make test-release-gpu IMAGE=trtvideo:release-qa MODEL_TOOLS_IMAGE=trtvideo:release-qa-tools
```

Only the test scripts are mounted, read-only. Production runs
`trtvideo doctor --hdr preserve` and `trtvideo doctor --hdr tonemap` before
the binding, color and video timeline tests. Both images must pass the static
external-weight ONNX workflow; model-tools must also pass the dynamic FP16
workflow. The containers run offline on device 0,
without registry credentials, the Docker socket, or a source-code override.

A published GitHub release pins both builds to the commit in the release
event. A GitHub-hosted job checks out that SHA and passes the verified
revision to the trusted `trtvideo-release` GPU runner. Before running any
checkout scripts, both runners fetch the exact tag from `origin` on every
attempt. The remote tag, local tag and `HEAD` must resolve to the event commit,
including for annotated tags. A deleted or moved remote tag stops a retry
even if the runner has a stale local copy. Both runners also require a clean
tree and the commit in `origin/main`. The hosted job also checks the project
version and dependency lock for prereleases, which build images only.

Run `uv run --no-project tests/release/check_workflow.py -v` to exercise the
inline guards on temporary Git history and sample distributions, including
a stale local tag, changed files after download and the documented CPU wheel pins.
These checks do not replace tag protection, protected release environments
or an isolated GPU runner. Do not move or reuse published tags.

Each package gets a signed, resumable `candidate-<run_id>`. Both exact digests must
pass the packaging checks, anonymous pulls and GPU gate before either package
gets version or commit tags. Both images must retain the NVIDIA container
license. Model-tools and the native demo install must import the export stack
with CPU-only builds of both torch and torchvision.
After the GPU gate, the runner fetches the tag
again from `origin` and stops if it is missing or points to another commit.
Only the current stable GitHub release updates
`latest`, after both sets of immutable tags have been verified in the registry.

Before image promotion, the runner prepares records for the GitHub release:

- `trtvideo-release.txt` ties the tag and source commit to both image digests
  and, for stable releases, SHA-256 checksums for both distributions and
  both native constraints files.
- `trtvideo-image-digest.txt` and `trtvideo-model-tools-image-digest.txt` list
  the installed FFmpeg, x264 and x265 runtime package versions in each image.
- Stable releases also attach `trtvideo-gpu-constraints.txt` and
  `trtvideo-demo-constraints.txt` from the [native GPU tests](#restore-a-tested-native-environment).
  They are not included in the distribution pair sent to PyPI.

The records are attached after image promotion. They identify the tested
artifacts, not the outcome of the subsequent PyPI job. See the Actions
summary for the GPU, driver and test outcome.

The two registry packages cannot be updated atomically. If publication is
interrupted, rerun the **same** Actions run on a trusted GPU runner. It rechecks
signed candidates, reruns the gate and finishes missing tags without rebuilding
the verified images. A conflicting version/commit tag is an error, not an
instruction to overwrite it. Lookup uses a repository-scoped GHCR pull token
and verifies the top-level manifest bytes against the registry digest.
Only a manifest endpoint's OCI `MANIFEST_UNKNOWN` or `NAME_UNKNOWN` 404 means
"absent"; a token error, proxy 404, timeout or rate limit stops the release.
To exercise failure and retry without a GitHub
release or GHCR access, run `python3 tests/release/check_promotion.py -v` on a
Linux Docker host with Git, Buildx, Make and jq. CI runs this same command on the host
so the checks container does not need the Docker socket. It uses a disposable
loopback registry and tiny image indexes. The GPU gate and GitHub latest-release
lookup are simulated; no release images or public tags are written.

### Release Candidate Retention

Keep a promoted candidate alias: it points at the **same digest** as the
release, not another copy of the image. Never delete that package version
to remove the candidate tag. Failed or cancelled runs retain their candidates
for at least 30 days so that the [same Actions run can be retried](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/re-run-workflows-and-jobs).

For manual review, list versions of each package without modifying it:

```bash
set -o pipefail
for package in trtvideo trtvideo-model-tools; do
  echo "$package"
  gh api --paginate "/users/egor-fedorov/packages/container/$package/versions?per_page=100" |
    jq -cf .github/scripts/review-release-candidates.jq
done
```

For an organization use `/orgs/OWNER/...`. The report lists only versions
last updated more than 30 days ago with at least one tag and **only**
`candidate-<run_id>` tags. It omits untagged platform manifests, attestations,
and any digest with a release, SHA, latest or unrecognized tag.
It is not a deletion list. With no publication in progress, confirm all
listed run IDs are abandoned and outside the retry window; check the digest
against release records and image references. Immediately before manually
[deleting a package version](https://docs.github.com/en/packages/learn-github-packages/deleting-and-restoring-a-package),
recheck its ID, digest and full tag set. If anything is unknown, keep it.
There is no scheduled cleanup or delete step in the release job.

### PyPI Publication

Starting with the next stable public GitHub release, the same workflow builds
the wheel and sdist once on a GitHub-hosted runner. The release tag must match
`vMAJOR.MINOR.PATCH` and the project version. Both the GPU and PyPI jobs
download the same Actions artifact by ID, verify its digest and require
exactly the two filenames and SHA-256 checksums recorded at build time.
The GPU job installs the candidate wheel before promoting the Docker images.
The host needs the [native prerequisites](../README.md#native-linux-with-uv)
and a disk-backed runner temp directory; uv provisions Python 3.12 if needed.
The GitHub-hosted PyPI job publishes both files without rebuilding. PRs, branch pushes and
prereleases never publish to PyPI. To retry a transient failure, rerun the
failed jobs in the same release run while its artifact is retained (14 days).

The one-time [PyPI Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
for `trtvideo` uses GitHub owner `egor-fedorov`, repository `trtvideo`, workflow
filename `release.yml` and environment `pypi`. Use that exact GitHub Environment
name; no secrets or variables are needed. Only the publishing job uses this
environment and requests a short-lived PyPI credential via OIDC. For additional
protection, restrict the environment's deployment tags to `v*`.

#### Manual TestPyPI rehearsal

Before the first PyPI release or a change to the CPU pins, verify that
[TestPyPI](https://packaging.python.org/en/latest/guides/using-testpypi/)
accepts the `+cpu` requirements in both distributions. Local metadata checks
and installation do not exercise server-side validation.

1. Use a disposable checkout with an unused project version on TestPyPI.
   Build into an empty directory with the [native package](#native-package)
   procedure. Do not edit the wheel or remove the CPU pins.
2. With the maintainer's approval, use a separate TestPyPI account and token.
   Run the following **manual upload** from the directory containing only
   the verified wheel and sdist. Never use the production PyPI credential.

   ```bash
   uvx twine check --strict ./*.whl ./*.tar.gz
   uvx twine upload --repository-url https://test.pypi.org/legacy/ ./*.whl ./*.tar.gz
   ```

3. Check that the TestPyPI release lists both filenames with their local
   SHA-256 digests and that its JSON metadata (`info.requires_dist`) retains
   the Linux x86_64 `+cpu` pins for torch and torchvision. Record the version
   and outcome; a rejection or partial upload blocks release pending review.
   Do not promote the test files or change the project's release version for
   this rehearsal.
