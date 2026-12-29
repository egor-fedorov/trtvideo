# trtvideo

[![CI](https://github.com/egor-fedorov/trtvideo/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/egor-fedorov/trtvideo/actions/workflows/ci.yml)
[![CodeQL](https://github.com/egor-fedorov/trtvideo/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/egor-fedorov/trtvideo/actions/workflows/codeql.yml)
[![Dockerfile Validation](https://github.com/egor-fedorov/trtvideo/actions/workflows/docker-build.yml/badge.svg?branch=main)](https://github.com/egor-fedorov/trtvideo/actions/workflows/docker-build.yml)
[![Release](https://img.shields.io/github/v/release/egor-fedorov/trtvideo?display_name=tag&sort=semver)](https://github.com/egor-fedorov/trtvideo/releases/latest)
[![PyPI](https://img.shields.io/pypi/v/trtvideo?label=PyPI)](https://pypi.org/project/trtvideo/)
[![License](https://img.shields.io/github/license/egor-fedorov/trtvideo)](LICENSE)

Upscale video with TensorRT on Linux. Run the [Docker demo](#quick-start)
or [install from PyPI](#native-linux-with-uv). Raw video frames stay on the
GPU from NVDEC through color conversion and TensorRT inference to NVENC.

https://github.com/user-attachments/assets/826e16e7-754d-4e27-8094-cb86cbfaf0c6

*Illustrative 2x detail crop from the pinned demo. Left: the 720p input
scaled with Lanczos. Right: `trtvideo` with `RealESRGAN_x2plus`. Both sides
use identical frames and final encoding. Source:
["Jacqueville beach in may 2026 (0)"](https://commons.wikimedia.org/wiki/File:Jacqueville_beach_in_may_2026_(0).webm)
by Poro26, CC BY-SA 4.0. The comparison is silent.*

On RTX 4090, SPAN 720p reached **100.149 FPS** versus **91.755 FPS** for
TheAnimeScripter, the fastest tuned alternative on this workload, using
**0.74 vs 2.14 CPU cores**. The [full comparison](#measured-throughput-and-resource-use)
also shows where throughput was at parity.

## Contents

- **Run it:** [Docker Quick Start](#quick-start) · [Native Linux with PyPI and uv](#native-linux-with-uv) · [Demo details](#demo-details)
- **Compare results:** [RTX 4090](#rtx-4090) · [RTX 3090](benchmarks/results/rtx-3090/README.md) · [Scope and alternatives](#scope-and-alternatives)
- **Use your model:** [Compatibility matrix](#compatibility-matrix) · [Check another model](#check-another-model) · [Docker workflow](#docker-workflow)
- **Process your video:** [CLI reference](#cli-reference) · [Encoding](#encoding) · [SDR and HDR media contract](#media-contract)
- **Set up a host:** [Host requirements](#host-requirements) · [Build the image](#build-the-image) · [Environment check](#environment-check)
- **Develop or reproduce:** [Architecture](#architecture) · [Quality checks](#quality-checks) · [GPU benchmark runbook](benchmarks/GPU_RUNBOOK.md#goal-interface) · [Documentation](#documentation) · [License](#license)

## Quick Start

Try the five-second demo from any writable directory on a Linux host with an
NVIDIA driver and Docker GPU passthrough. No checkout or model preparation is
needed. Use the **v0.8.0** model-tools image:

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" --workdir /work \
  ghcr.io/egor-fedorov/trtvideo-model-tools:v0.8.0 \
  trtvideo demo --root .demo
```

The first run downloads the source clip and RealESRGAN weights, builds an
engine for your GPU, and upscales five seconds of video. Open
`.demo/output/demo_1440p.mp4` on the host. Rerun from the same directory to
reuse the downloads and engine. See [Demo Details](#demo-details) for the
validation report and cache options.

**Upgrading from v0.7.0?** Rebuild your TensorRT engines and timing caches
for TensorRT 11.5 before processing your own videos. The demo manages its
own cache. For the previous images, use the
[v0.7.0 instructions](https://github.com/egor-fedorov/trtvideo/blob/v0.7.0/README.md).

**Already have an engine?** Use the smaller production image for your own video:

```bash
docker pull ghcr.io/egor-fedorov/trtvideo:v0.8.0
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" \
  --workdir /work \
  ghcr.io/egor-fedorov/trtvideo:v0.8.0 trtvideo \
  --engine model.engine \
  --input input.mp4 \
  --output output.mp4
```

Use a version tag instead of `latest` for reproducible deployments. TensorRT
engines are GPU- and runtime-specific, so they are not bundled in the image.
See the [Docker workflow](#docker-workflow) to prepare your own model.

## Native Linux With uv

Run on **Linux x86_64 with Python 3.12** without Docker, a system TensorRT
installation or the CUDA toolkit. For video processing you need:

- An NVIDIA GPU and driver with NVDEC and NVENC support
  (`nvidia-smi`, `libnvcuvid.so.1`, `libnvidia-encode.so.1`). For HDR, use a
  driver that can [load PTX](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
  from CUDA 13.5.
- FFmpeg with `ffprobe`, `libx264` and the MP4 muxer's `-movie_timescale`
  option (tested with FFmpeg 5.1 and 6.1). HEVC output also needs `libx265`
  for preflight. Video encoding itself uses NVENC.
- Access to PyPI and NVIDIA's wheel server. The TensorRT download alone is
  about 3.84 GB. Allow additional space for the environment and download cache.

### Install From PyPI

The base [`trtvideo` package](https://pypi.org/project/trtvideo/) installs
the CLI without the GPU runtime. Choose an extra for your task:

| Extra | Use it for | PyTorch |
|---|---|---|
| `trtvideo[gpu]` | Build TensorRT engines and process videos | Not installed |
| `trtvideo[export]` | Export checkpoints and prepare ONNX models without installing TensorRT | CPU |
| `trtvideo[demo]` | Run the demo or combine processing and export | CPU |

In a new directory, use [uv](https://docs.astral.sh/uv/getting-started/installation/)
to install the GPU runtime and check the host:

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python 'trtvideo[gpu]==0.8.0'
.venv/bin/trtvideo --version
.venv/bin/trtvideo doctor
```

**Process your own video.** Build an engine from a [static ONNX model](docs/MODEL_CONTRACT.md)
matching the input resolution and try the first 30 frames. Skip the build
if you already have a compatible native engine.

```bash
.venv/bin/trtvideo build-engine model.onnx --output model.engine
.venv/bin/trtvideo --engine model.engine --input input.mp4 \
  --output sample.mp4 --max-frames 30
```

Remove `--max-frames 30` to process the full video. Native installs use
TensorRT 11.5.0.63, not the NGC build in Docker. When switching runtimes,
rebuild from ONNX and keep engines, timing caches and demo directories separate.

**No model yet?** Install `demo` instead of `gpu` or add it to the same
environment. It includes both `gpu` and `export`. The demo downloads the
sample clip and weights on first use. Only export uses CPU PyTorch.

```bash
uv pip install --python .venv/bin/python --torch-backend cpu 'trtvideo[demo]==0.8.0'
.venv/bin/trtvideo demo --root .demo-native
```

The video and validation report are in `.demo-native/output/demo_1440p.mp4`
and `.demo-native/demo-result.json`. For export only, replace `[demo]` with
`[export]` in the install command and keep `--torch-backend cpu`.

**Using pip?** In an activated Python 3.12 virtual environment, run
`python -m pip install 'trtvideo[gpu]==0.8.0'`. For `demo` or `export`, first
[install the pinned CPU builds of torch and torchvision](docs/TESTING.md#native-package)
from the PyTorch CPU index, then install the desired extra from PyPI.

To match the dependency versions tested for a release, use its
[GPU or demo constraints file](docs/TESTING.md#restore-a-tested-native-environment).

### Install From Source

A checkout uses the repository lock and already selects the CPU PyTorch index:

```bash
git clone https://github.com/egor-fedorov/trtvideo.git
cd trtvideo
uv run --locked --no-dev --extra gpu trtvideo doctor
uv run --locked --no-dev --extra demo trtvideo demo --root .demo-native
```

Published benchmarks and compatibility reports still require their Docker
environments. On platforms other than Linux x86_64 the `gpu` and `demo`
extras install only the base CLI, not a working inference stack. WSL is not
a validated target either. Use `trtvideo doctor` to check runtime readiness.

## Measured Throughput And Resource Use

The September 2026 campaigns compare **trtvideo / vs-mlrt / TheAnimeScripter (TAS)**
at revision `b5bf437` on TensorRT **11.2.1.2**, not today's production build.
Each FPS result divides 1,000 frames by the measured process lifetime,
including startup and shutdown. It is not a steady-state rate for a long stream.
The external profiles were tuned and quality-checked independently.
TAS is a separate product, not another vs-mlrt wrapper.

Across independent RTX 3090 and RTX 4090 sessions, RealESRGAN stays within 1.8%
of the fastest tuned external result. SPAN ranges from parity on RTX 3090 to
`trtvideo` leads of 9.1% and 4.6% on RTX 4090. The fastest external result in
each row uses 2.0-10.6x as much attributed CPU and 1.2-2.8x as much peak VRAM.

### RTX 4090

| Workload | End-to-end FPS (trtvideo / fastest external) | CPU cores (trtvideo / external) | Peak VRAM (trtvideo / external) |
|---|---:|---:|---:|
| RealESRGAN_x2plus 720p -> 1440p | 10.443 / 10.399 TAS (+0.4%) | 1.02 / 2.00 | 2.44 / 2.99 GiB |
| RealESRGAN_x2plus 1080p -> 4K | 4.469 / 4.515 vs-mlrt (-1.0%) | 1.01 / 2.27 | 4.42 / 7.72 GiB |
| SPAN 720p -> 1440p | 100.149 / 91.755 TAS (+9.1%) | 0.74 / 2.14 | 1.71 / 2.26 GiB |
| SPAN 1080p -> 4K | 48.569 / 46.419 TAS (+4.6%) | 0.57 / 2.22 | 2.74 / 3.83 GiB |

These end-to-end measurements use an RTX 4090 at its stock 450 W board limit
with a Ryzen 7 5700X3D. Under the predeclared +/-5% parity band, SPAN 720p is a
confirmed speed advantage; the other three rows are parity results.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/results/rtx-4090/figures/throughput-resources-dark.svg">
  <img alt="End-to-end throughput, attributed CPU, and peak VRAM for trtvideo versus the fastest external implementation on RTX 4090" src="benchmarks/results/rtx-4090/figures/throughput-resources-light.svg">
</picture>

Each row normalizes the fastest external result to 100% while retaining the
measured FPS in each bar; CPU and VRAM use linear absolute scales.

Source: the privacy-reviewed [RTX 4090 tuned result](benchmarks/results/rtx-4090/tuned.json),
measured on 2026-09-07 from clean revision `b5bf437`. See the
[full RTX 4090 report](benchmarks/results/rtx-4090/README.md) and
[benchmark methodology](benchmarks/methodology.md) for complete provenance,
quality gates, and the tuning contract. Failed attempts were archived and
retried, not included as FPS results. RealESRGAN 1080p required five rotated
rounds and retains a vs-mlrt outlier under the declared 4-of-5 stability policy.

<details>
<summary><strong>RTX 3090 independent replication</strong></summary>

| Workload | End-to-end FPS (trtvideo / fastest external) | CPU cores (trtvideo / external) | Peak VRAM (trtvideo / external) |
|---|---:|---:|---:|
| RealESRGAN_x2plus 720p -> 1440p | 6.216 / 6.328 vs-mlrt (-1.8%) | 1.01 / 2.17 | 2.19 / 3.68 GiB |
| RealESRGAN_x2plus 1080p -> 4K | 2.795 / 2.831 vs-mlrt (-1.3%) | 1.01 / 2.17 | 4.17 / 7.45 GiB |
| SPAN 720p -> 1440p | 55.782 / 55.174 vs-mlrt (+1.1%) | 0.56 / 5.92 | 1.37 / 3.84 GiB |
| SPAN 1080p -> 4K | 26.181 / 25.301 TAS (+3.5%) | 0.48 / 2.20 | 2.59 / 3.42 GiB |

The RTX 3090 session used a 350 W board limit and Ryzen 5 5600. All four rows
are inside the same +/-5% parity band. Thermal-invalid attempts were archived
and retried; all 36 retained campaign runs passed. See the
[full RTX 3090 report](benchmarks/results/rtx-3090/README.md).

</details>

## Architecture

### trtvideo GPU-Resident Path

For limited-range BT.709 SDR with dense FP32 model inputs and outputs,
trtvideo uses two fused CUDA kernels when supported: one before TensorRT
and one after. Other SDR configurations use CV-CUDA. Both paths keep raw
pixels on the GPU between NVDEC and NVENC. See the
[pipeline diagram and buffer lifecycle](docs/ARCHITECTURE.md#trtvideo-gpu-resident-path).

### VapourSynth Benchmark Path (As Measured)

The measured vs-mlrt configuration runs TensorRT on the GPU but transfers
frames for host-side processing. The [comparison diagram](docs/ARCHITECTURE.md#vapoursynth-benchmark-path-as-measured)
shows where the copies occur. It describes that benchmark configuration,
not all VapourSynth pipelines or TheAnimeScripter.

## Scope And Alternatives

`trtvideo` deliberately optimizes one narrow contract: headless, file-to-file,
full-frame TensorRT video processing in Docker with explicit model, media, and
validation contracts. Choose it when all of the following matter:

- an explicit ONNX/TensorRT model instead of a packaged model catalog;
- repeatable batch or service execution from a headless Docker container;
- an NVIDIA-only path that keeps raw frames on the GPU from decode through
  learned inference and encode;
- auditable model, media-preservation, output-quality, and benchmark evidence.

If the priority is a GUI, cross-vendor execution, a general processing graph,
or streaming analytics, one of the broader tools below is a better fit. These
are scope boundaries, not unmeasured performance rankings.

### NVIDIA DeepStream

[DeepStream](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_Overview.html)
is a GStreamer-based SDK for GPU-accelerated streaming analytics and TensorRT
inference. Choose it for multi-stream ingestion, analytics metadata, or a larger
streaming application. `trtvideo` provides a smaller ready-made path when one
full-frame model transforms a video file and the surrounding media must be
preserved.

**Benchmark status:** not included because the harness has no pinned DeepStream
pipeline implementing the same file-to-file model and media contract.

### Video2X

[Video2X](https://github.com/k4yt3x/video2x) is a cross-platform upscaling and
frame-interpolation application with packaged Real-ESRGAN, Real-CUGAN, and RIFE
paths through ncnn and Vulkan. Choose it for a GUI, a cross-platform Vulkan
workflow, or its packaged model set. `trtvideo` instead accepts an explicit
static TensorRT engine and trades that generality for a reproducible NVIDIA-only
runtime contract.

**Benchmark status:** excluded from the current same-model matrix. Video2X 6.4.0
supplies the non-anime
[`realesrgan-plus` model at x4](https://github.com/k4yt3x/video2x/tree/6.4.0/models/realesrgan),
whereas this matrix uses the canonical
`RealESRGAN_x2plus` checkpoint at x2. A future cross-backend comparison can
convert those exact x2 weights to ncnn, but the artifact must first pass the
same model-space and product-output gates. The current exclusion is not an
assumption that Video2X is slower or lower quality.

### chaiNNer

[chaiNNer](https://chainner.app/) is a visual node editor for composing image
processing chains across PyTorch, NCNN, ONNX, and TensorRT, including iteration
over video frames. Choose it for model exploration and custom interactive
workflows. `trtvideo` is the narrower headless runtime for repeatedly executing
one validated video pipeline from the command line or another service.

**Benchmark status:** not included because the harness has no pinned chaiNNer
graph implementing the canonical model and media contract.

### FFmpeg With NVIDIA Acceleration

[FFmpeg with NVDEC, CUDA filters, and NVENC](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/ffmpeg-with-nvidia-gpu/index.html)
can keep conventional decode, resize, colorspace conversion, and encode work on
the GPU. Use it directly when learned inference is not required. `trtvideo`
adds a full-frame TensorRT model between decode and encode. Once NVENC has
finished, FFmpeg combines the timestamped video track with the source's
non-video streams without re-encoding them.

**Benchmark status:** not included because the documented NVDEC/CUDA/NVENC path
has no equivalent learned-model stage; its FPS would measure transcoding rather
than the declared inference workload.

### VapourSynth And DGDecNV

VapourSynth remains a strong choice for scriptable filtering and a broad plugin
ecosystem. DGDecNV can provide NVDEC source decoding on Windows through an
AviSynth compatibility layer, but it is not part of the pinned Linux workflows
and does not remove the host-memory boundaries around `libvstrt`.

**Benchmark status:** the September publications compare vs-mlrt and TAS with
`trtvideo`. TAS replaces VSGAN-tensorrt-docker from the historical campaigns,
rather than measuring two variants of the vs-mlrt stack. The
exact measured configuration and transfer rationale are documented in the
[architecture guide](docs/ARCHITECTURE.md#vapoursynth-benchmark-path-as-measured)
and [benchmark methodology](benchmarks/methodology.md#purpose).

## Documentation

- [Architecture](docs/ARCHITECTURE.md) - inference, TensorRT runtime, and video
  pipeline architecture.
- [Model Contract](docs/MODEL_CONTRACT.md) - supported tensor contract, model
  preparation paths, conformance checks, and compatibility reporting.
- [Testing](docs/TESTING.md) - Docker checks, native GPU tests and release acceptance.
- [Contributing](CONTRIBUTING.md) - development workflow and pull-request
  expectations.
- [Security](SECURITY.md) - supported revisions and private vulnerability
  reporting.
- [Licensing](docs/LICENSING.md) - distribution boundary and audited release
  inventory.
- [Third-Party Notices](THIRD_PARTY_NOTICES.md) - licenses and terms retained by
  container dependencies.
- [Roadmap](docs/ROADMAP.md) - current development directions.
- [Changes](docs/CHANGES.md) - versioned changes and versioning rules.
- [Performance Log](docs/PERFORMANCE_LOG.md) - measured performance changes.
- [Benchmark Methodology](benchmarks/methodology.md) - workloads and comparison
  rules.
- [Benchmark Results](benchmarks/results/README.md) - publication status and
  privacy-reviewed result snapshots when available.

## Host Requirements

Docker GPU runs require a host with the following components already configured:

- an NVIDIA driver;
- Docker;
- GPU passthrough for `docker run --gpus all`.

## Build The Image

Build the production image used for engine compilation and video processing:

```bash
make build
```

The default production image is `trtvideo:latest`. It contains video processing,
static-ONNX compatibility, input preparation/reporting, and `build-engine`, but
not PyTorch or model conversion tools. Use
`make build IMAGE=example/name:tag` to select another name.

Production and model-tools source builds use the digest-pinned NVIDIA TensorRT
`26.11-py3` base (TensorRT 11.5, CUDA 13.5, Python 3.12). Rebuild your engines
from ONNX, use a fresh timing cache, and run `trtvideo doctor` and a short
processing smoke test after upgrading. Released tags retain their original
runtime. The [controlled benchmark profile](benchmarks/methodology.md) pins
its own TensorRT version; its published FPS are not measurements of 26.11.

Model export, dynamic ONNX preparation, checkpoint compatibility checks, and
the self-contained demo use a separate image:

```bash
make build-model-tools
```

That target writes `trtvideo:model-tools` by default. Versioned GitHub releases
publish the narrow production image as `ghcr.io/egor-fedorov/trtvideo` and the
conversion toolchain as `ghcr.io/egor-fedorov/trtvideo-model-tools`. Each image
has its own immutable digest, SBOM, build provenance, and signed attestation.
Benchmark images are not published.

The image sets `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`, which is
required for NVDEC/NVENC through PyNvVideoCodec. Containers run with
`--gpus all`.

## Environment Check

After building the production image, verify the static runtime environment
before preparing a model or processing a video:

```bash
mkdir -p output
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/output:/output" \
  trtvideo:latest trtvideo doctor --disk-path /output
```

The command initializes CUDA and TensorRT and tests a small CV-CUDA allocation
on the selected GPU. It checks the NVIDIA driver, NVDEC/NVENC entry points,
PyNvVideoCodec, available VRAM, FFmpeg and ffprobe. For the container preflight,
SDR and tonemap need `libx264` with `yuv420p`; HDR preservation needs `libx265`
with `yuv420p10le`. Video encoding still uses NVENC.
Use `--gpu-id` and `--disk-path` to select the GPU and output directory.
For a new directory, `doctor` checks free space and write access at the nearest
existing parent without creating anything.

For HDR preservation, run `trtvideo doctor --hdr` (equivalent to
`--hdr preserve`). It checks the CUDA driver bindings and NVRTC, then queries
the selected GPU for HEVC Main10 decode and encode support. For HDR-to-SDR
conversion, use `trtvideo doctor --hdr tonemap`: it requires the same decoder
but checks the default 8-bit H.264 encoder instead. These static checks do not
compile a kernel, test a particular resolution, or process a frame. The default
SDR check does not require either HDR profile or NVRTC. Both
the native GPU installation and the published Docker images target Linux x86_64.

If CUDA cannot select the requested device, the GPU, CUDA, CV-CUDA and VRAM checks all
fail. After selection they report independently: a failed memory query does
not invalidate a detected GPU name or API version. Any failed required check
still makes the command exit nonzero.

The CUDA line reports the runtime exposed by `cuda-bindings` and the driver
API version, not the container's toolkit version. These versions can differ;
the TensorRT line reports the installed TensorRT Python bindings.

`doctor` answers whether the static runtime prerequisites are usable. It does
not validate a model-specific TensorRT engine, input codec, required VRAM, or
throughput; those remain workload-dependent and require a short processing
smoke test.

## Demo Details

`trtvideo demo` runs in the model-tools image or with the native demo extra.
It downloads the pinned
`RealESRGAN_x2plus` v0.2.1 weights and the 20.1 MB Wikimedia original
[`Jacqueville beach in may 2026 (0)`](https://commons.wikimedia.org/wiki/File:Jacqueville_beach_in_may_2026_(0).webm)
by Poro26 under CC BY-SA 4.0. It verifies both assets by size and SHA256, then
prepares a five-second, 120-frame excerpt with audible surf. It exports only
the 720p ONNX, converts it to mixed FP16, builds a TensorRT engine on the
current GPU, runs the `nvcodec` pipeline, and fully validates the 1440p output.
The browser-friendly MP4 uses high-bitrate AAC to avoid audible degradation
when transcoding the source Opus track.

Verified assets are cached under the ignored `.demo/` directory. Git and
Docker also ignore the native quick start's `.demo-native/` directory. The final
video and machine-readable validation report are:

```text
.demo/output/demo_1440p.mp4
.demo/demo-result.json
```

If the GPU host cannot reach the sources, copy the two verified originals
from another run of the same version into the chosen demo root:
`models/RealESRGAN_x2plus.pth` and `sources/Jacqueville-beach-2026.webm`.
The demo checks their size and SHA-256 before reuse. Do not copy the engine
or timing cache from another machine.

Use `trtvideo demo --root DIR` to keep the cache and output elsewhere,
`--gpu-id N` to select a visible GPU, or `--force` to rebuild generated
assets. Keep the root on a mounted host directory so it survives `--rm`;
use a separate root for each GPU if switching between cards. Two demos cannot
write to the same root concurrently; choose another `--root` or wait for the first.
Demo checks the FP16 graph against the FP32 export, conversion settings and
tool versions. If the graph is damaged or its receipt is missing or stale,
demo prepares and validates a new pair before replacing the cached files.
The output video and report replace the previous pair only after validation.
Demo reuses an engine only when the model, engine bytes, GPU UUID, CUDA
runtime and TensorRT version match. Moving the same card to another visible
index does not invalidate it. A processing error is reported as-is; it never
triggers an automatic rebuild. Use `--force` to request one explicitly.
From a checkout, `make demo` builds the local model-tools image and runs the
same command; `DEMO_GPU_ID=1` and `DEMO_FORCE=1` are its Make equivalents.
`make demo-clean` removes the checkout's demo cache. The validation report records
the model and video URLs, immutable hashes, attribution, licenses, selected
source interval, processed assets, and relative input/output chroma retention.
The prepared input cache is bound to the source hash and complete FFmpeg command,
so source or preparation changes cannot silently reuse an older clip.
The prepared and enhanced videos remain CC BY-SA 4.0 adaptations; attribution,
license, and modification details are also embedded in their MP4 metadata.

## Models

### Compatibility Matrix

| Model | Task | Scale | Status | Evidence |
|---|---|---:|---|---|
| [`RealESRGAN_x2plus`](https://openmodeldb.info/models/2x-realesrgan-x2plus) | Super-resolution | 2x | `validated` | [RTX 3090](benchmarks/results/rtx-3090/README.md#quality-gates), [RTX 4090](benchmarks/results/rtx-4090/README.md#quality-gates) |
| [`2xLiveActionV1_SPAN`](https://openmodeldb.info/models/2x-LiveActionV1-SPAN) | Super-resolution | 2x | `validated` | [RTX 3090](benchmarks/results/rtx-3090/README.md#quality-gates), [RTX 4090](benchmarks/results/rtx-4090/README.md#quality-gates) |
| [`BSRGANx2`](https://openmodeldb.info/models/2x-BSRGAN) | Super-resolution | 2x | `community-reported` | [Report #22](https://github.com/egor-fedorov/trtvideo/issues/22) |
| [`1xDeH264_realplksr`](https://openmodeldb.info/models/1x-DeH264-realplksr) | H.264 artifact removal | 1x | `community-reported` | [Report #24](https://github.com/egor-fedorov/trtvideo/issues/24) |

Statuses describe evidence, not an architectural allowlist:

- `validated` - a published benchmark run passed the shared-input inference and
  product-output quality gates;
- `community-reported` - a reproducible public compatibility issue records a
  successful run, but the model has not passed the publication protocol;
- `untested` - no accepted compatibility evidence exists yet.

### Check Another Model

Use the [one-command compatibility check](docs/MODEL_CONTRACT.md#one-command-compatibility-check)
for the Docker commands and the final issue submission. Choose **model-tools**
for a checkpoint or dynamic ONNX; a static ONNX also works in the production
image. Use a versioned image for public evidence. No input video is required.
The check writes `compatibility-report/model-compatibility-issue.md` on your
host; review and submit that file. No matrix PR is needed from the reporter.
For a failed step, see the [manual workflow](docs/MODEL_CONTRACT.md#manual-low-level-workflow).

### Local Layout

Use checkpoints and ONNX files from trusted sources. Build engines yourself
or obtain them from a trusted provider. A matching sidecar hash checks file
integrity, not who produced the engine. See the [trust policy](SECURITY.md#model-artifacts).

Model weights, ONNX files, and TensorRT engines are not included in the
repository. The recommended local structure is:

```text
models/
  pretrained/   # source .pth checkpoints
  onnx/         # source and prepared .onnx files
  engines/      # TensorRT .engine files and .engine.json sidecars
  cache/        # TensorRT timing cache
```

This structure is a convention used by the examples, not a CLI restriction. Any
path available inside the container may be used. With
`-v "$PWD/models:/app/models"`, the local `./models` directory is available to
commands as `models/`.

`export-onnx` loads compatible image-to-image `.pth` checkpoints through
Spandrel. It infers a uniform integer scale from the source model and requires
every exported resolution to preserve it. The published compatibility matrix
currently validates 2x models. An existing ONNX file can be passed directly to
`prepare-onnx`. Use one or more `--size WIDTHxHEIGHT` arguments to export only
selected resolutions.

## Docker Workflow

Build both local targets before following the complete model-to-video workflow:

```bash
make build-model-tools
make build
```

The conversion steps use `trtvideo:model-tools`; engine compilation and video
processing can use either that image or the narrower `trtvideo:latest`
production image. `compatibility-check` is available in both: checkpoint and
dynamic-ONNX workflows require model-tools, while static ONNX runs end-to-end
in production.

### 1. Export `.pth` To ONNX

Place the checkpoint at `models/pretrained/RealESRGAN_x2plus.pth` in your
checkout. Run the examples from there with a writable `models/` directory;
the container uses your UID/GID so you own the generated files on the host.

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/app/models" \
  trtvideo:model-tools trtvideo export-onnx \
  --model-path models/pretrained/RealESRGAN_x2plus.pth \
  --name model \
  --size 1280x720
```

Without `--size`, the exporter creates the default 1280x720 and 1920x1080
variants. Before writing them, it exports a deterministic 16x16 probe and
compares ONNX Runtime CPU output with the original FP32 PyTorch model.
The command fails on a shape, finite-value, or numerical-contract mismatch and
writes `NAME.export-conformance.json` beside successful ONNX variants. This
model-tools preflight is not part of video runtime or benchmark timing.

### 2. Prepare ONNX

Step 1 produced the static FP32 graph `models/onnx/model_720p.onnx`.
Convert it to mixed FP16 without resizing it:

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/app/models" \
  trtvideo:model-tools trtvideo prepare-onnx \
  models/onnx/model_720p.onnx \
  --precision fp16
```

`--precision fp16` converts the graph to mixed FP16 with `onnxconverter-common`.
The checkpoint export above keeps its FP32 input and output. For other ONNX
models, each boundary retains its own original type (FP32 or FP16).
Preparation checks the saved names, shapes and types without a GPU.
If you already have a dynamic ONNX graph instead, see
[how to prepare a fixed-size variant](docs/MODEL_CONTRACT.md#start-from-existing-onnx).

### 3. Build A TensorRT Engine

Compilation time depends on the model and GPU. An engine is tied to the
TensorRT version and GPU class.

`build-engine --gpu-id N` and `trtvideo --gpu-id N` both use the visible CUDA
index (default 0). For example, with `CUDA_VISIBLE_DEVICES=2,0`, index 1
selects the second visible card (physical index 0). The optional timing cache
is reusable across models on the same device and stack at the same builder
settings. Keep its `.json` receipt alongside it: a missing, legacy, or
mismatched receipt starts a fresh cache, replaced only after a successful build.

```bash
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/app/models" \
  trtvideo:latest trtvideo build-engine \
  models/onnx/model_720p_fp16.onnx \
  -o models/engines/model_720p.engine \
  --timing-cache models/cache/trt.cache
```

For a quick iteration, try adding `--opt-level 3` (range 0–5, project default 5).
If GPU memory is tight, try `--workspace-gib 1` (default 8). This limits scratch
space for tactic selection, not total VRAM. A lower limit can rule out a fast
tactic or leave no usable tactic; check the resulting engine on your workload.

`build-engine` automatically creates a sidecar manifest next to the engine:

```text
models/engines/model_720p.engine.json
```

The sidecar stores the ONNX hash, engine hash, TensorRT version, precision,
input/output shapes, profile, builder flags, optimization level and workspace
limit in bytes. If you select another location
with `build-engine --manifest PATH`, pass `--engine-manifest PATH` to
`trtvideo` when processing. Without a sidecar the runtime assumes an SDR model;
to preserve HDR, keep the [matching color declaration](docs/MODEL_CONTRACT.md#engine-color-declaration).

For FP32, skip step 2 and build from `models/onnx/model_720p.onnx`.
TensorRT 11 takes precision from the ONNX graph, not a builder flag.

#### Dynamic Engine: Build Only

A dynamic ONNX can be built directly when an explicit TensorRT optimization
profile is provided:

```bash
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/app/models" \
  trtvideo:latest trtvideo build-engine \
  models/onnx/model.onnx \
  -o models/engines/model_dynamic_720p.engine \
  --min-shape input:1x3x360x640 \
  --opt-shape input:1x3x720x1280 \
  --max-shape input:1x3x1080x1920 \
  --timing-cache models/cache/trt.cache
```

The resulting dynamic engine cannot be used by the current video inference
runtime. `trtvideo` requires a static ONNX variant from `prepare-onnx` and a
corresponding static engine.

### 4. Process Video

`--engine` is required and must match the input video resolution. Decode, color
conversion, TensorRT inference, and encode remain on the GPU. The runtime
checks the engine input shape and exits on a mismatch.

```bash
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/app/models" \
  -v "$PWD/videos:/app/videos" \
  trtvideo:latest trtvideo \
  --engine models/engines/model_720p.engine \
  --bitrate-mbps 35 \
  --input videos/input.mp4
```

When `--output` is omitted, the command writes next to the input using the
`_processed` suffix, for example `input_processed.mp4`. Choose a single-file
output: `.mp4`, `.m4v` (MP4), `.mov` or `.mkv`. For other input extensions,
pass `--output` explicitly. Segmented formats such as DASH and HLS cannot
be published atomically and are rejected before muxing.

Provide exactly one video track, excluding attached cover art. For multi-angle
input, remux the desired track first. Explicitly interlaced SDR must be
deinterlaced before processing; an unknown field order alone is not rejected.
Use a constant frame size and pixel format. For H.264 and HEVC the CLI scans
compressed sequence headers before decoding, even with `--max-frames`. If the
sequence parameters change, split the input into constant-format clips first.

The pipeline replaces the source video with the enhanced stream and copies every
source audio, subtitle, data, and attachment stream without transcoding. A cover
reported as a video stream with `attached_pic` is neither processed nor copied;
an audio file with only cover art is not a video input. Full runs copy chapters.
The final file must retain any nonempty global `title` and `comment`. Other
global tags are copied on a best-effort basis: for example, MP4 can discard
custom MKV fields. Before TensorRT is initialized, a short
FFmpeg preflight verifies that all copied streams are supported by the selected
output container. For example, an MP4 output is rejected when an SRT subtitle or
attachment cannot be represented; choose an `.mkv` output in that case.

The replacement video track retains its language, track name and supported
disposition flags (for example, `original`). MKV can keep both a title and a
distinct handler name. MP4/MOV use the handler name for a single track name;
if two distinct names or a flag would be lost, the preflight stops before
inference. Use MKV in that case.

FFmpeg writes the final container to a temporary file next to the destination.
Only after the staged media passes its checks does it atomically replace the
requested path. A failure before that point leaves an existing output untouched.
The standalone processing CLI handles `SIGTERM` (including a normal Docker stop)
by unwinding the job and removing its temporary files. Allow time for cleanup:
forced termination with `SIGKILL` can leave temporary files behind.
Optional completion and profile reports are written afterwards; a reporting
error does not roll back a finished video. A new video gets normal file permissions
under the process umask; replacing a regular file preserves its read, write
and execute permissions. On bind mounts, use the host UID/GID as above so
the published file belongs to you. Allow room next to the output for one
additional compressed video track while the final container is being written.

Constant- and variable-frame-rate (VFR) video use the source presentation
timestamps. Uneven frame intervals and the original audio/video offset are
preserved to the precision of the output container; there is no FPS conversion.
MP4 and MOV use the audio clocks as well as video timing to avoid rounding
track offsets to milliseconds. Missing or non-increasing video timestamps
are an error, not a reason to guess a constant rate.
NVENC rate control and keyframe spacing use the average video rate when
available, falling back to the reported base rate. Neither replaces the
frame timestamps.

Finite files need not declare a frame count or container duration. For example,
a timestamped Matroska file can be decoded to EOF using the last video packet's
duration, even when the audio continues longer. If NVDEC starts at a later
keyframe in H.264 Matroska, the CLI retries from the first packet before
processing any frames. For MP4 trimmed without re-encoding, packets marked
for discard can help decode the first visible frame but do not count as
displayed frames. A skipped start or premature end that still conflicts with
source packets is an error. A frame limit with a known next timestamp checks
the requested prefix, not the unread tail. If the source bitrate is also unknown, pass
`--bitrate-mbps`.

Models see the coded width and height, even for portrait videos stored as a
rotated landscape raster. MP4, MOV and MKV outputs preserve 90/180/270-degree
display rotation and non-square pixels without rotating the model input.
Mirrored or arbitrary display transforms are rejected before GPU processing.
With an older FFmpeg without `-display_rotation`, use MP4 or MOV for rotated clips.

For background jobs, add `--cuda-wait blocking` to let the host thread sleep
while waiting for the GPU. On the fused SDR path this includes a wait before
each frame. In a [720p test of this strategy on an RTX 4060 Ti](docs/PERFORMANCE_LOG.md#2026-12-25---per-frame-waits-on-fused-sdr),
it saved 0.94 logical CPU cores on RealESRGAN and 0.42 on SPAN versus
`auto`, at a throughput cost of 0.10% and 0.44% respectively. Results depend
on the model and hardware. The default (`--cuda-wait auto`) leaves CUDA
scheduling unchanged. This option affects video processing, not engine building.

Human status, interval progress, and the final summary are written to `stderr`.
Progress uses the observed wall time for the latest frame-loop window rather
than the asynchronous per-frame submission time:

```text
[100/1000 10.0%] window 56.42 FPS | ETA 16s | last frame body 0.02s
```

Use `--quiet` to suppress this human output. For automation, request one
versioned completion document with `--result-json PATH`; `-` writes JSON to
`stdout`. The CLI routes diagnostics, including native SDK warnings, to
`stderr` even with `--quiet`:

```bash
mkdir -p artefacts
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/app/models" \
  -v "$PWD/videos:/app/videos" \
  trtvideo:latest trtvideo \
  --engine models/engines/model_720p.engine \
  --input videos/input.mp4 \
  --quiet \
  --result-json - > artefacts/process-result.json
```

The result is written only after the video has been committed successfully. It
records the engine, GPU, input/output shape and nominal frame rate, request parameters,
processed frame count, and distinct timing scopes. `frame_loop` covers decoded
frame iteration; `active_pipeline` also covers encoder drain and mux
finalization; `pipeline_wall` additionally covers in-process validation,
probing, preflight, and runtime initialization. It does not include Docker or
Python process startup, so use `benchmark-trtvideo` for full-process throughput.
The separate `frame_processing` object describes the host-side frame body and
must not be interpreted as throughput for the asynchronous GPU pipeline.

Long-running integrations can also request one compact JSON event at frame 1,
every `--log-interval`, and the final frame:

```bash
mkdir -p artefacts
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/app/models" \
  -v "$PWD/videos:/app/videos" \
  -v "$PWD/artefacts:/app/artefacts" \
  trtvideo:latest trtvideo \
  --engine models/engines/model_720p.engine \
  --input videos/input.mp4 \
  --quiet \
  --progress-jsonl /app/artefacts/process-progress.jsonl \
  --result-json /app/artefacts/process-result.json
```

Completion documents and progress events carry independent `document_type` and
`schema_version` fields. Report destinations must be distinct; in particular,
`--result-json -` and `--progress-jsonl -` cannot both own `stdout`.
File destinations must not be symlinks or alias each other, the input, engine
or its manifest, including via hard links. Result and profile files are
replaced only after the new document is complete. Progress starts a fresh
file after input and container checks, then streams events as they occur.
Shell redirection (`>`) opens its destination before the CLI can check it.

With `--max-frames`, the last selected video frame determines the cutoff, not
an estimate from FPS. Audio is copied in whole packets. If a copied subtitle
extends beyond the cutoff or its end cannot be verified, the command fails
without replacing the output. Trim the subtitles first, choose another cutoff
or process the full video. Chapters are omitted from shortened outputs.

Select a specific CUDA device:

```bash
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/app/models" \
  -v "$PWD/videos:/app/videos" \
  trtvideo:latest trtvideo \
  --gpu-id 1 \
  --engine models/engines/model_720p.engine \
  --input videos/input.mp4
```

### 5. Prepare A Benchmark Workload

Skip this and the following step for ordinary inference. To reproduce a
benchmark, the [GPU runbook](benchmarks/GPU_RUNBOOK.md#goal-interface)
prepares the pinned inputs and builds the engines on the selected GPU. For
asset preparation or verification alone, use the [asset commands](benchmarks/README.md#assets).
Workload parameters and source licenses are in the [methodology](benchmarks/methodology.md).

### 6. Benchmark

Benchmark tools are excluded from the production image. For a project-only
regression, an upstream-default comparison, or the tuned comparison used for
the published figures, start with the [GPU runbook](benchmarks/GPU_RUNBOOK.md#goal-interface).
Each workflow prepares its assets, builds engines on the selected GPU and runs
short smoke tests before measurement. You can [select one model and resolution](benchmarks/GPU_RUNBOOK.md#selecting-a-subset)
or [run its quality gates without timing a campaign](benchmarks/GPU_RUNBOOK.md#run-quality-gates-without-a-campaign).

`benchmark-trtvideo` can also be called directly for an arbitrary video-only
input. Build the benchmark image and compile the ONNX from step 2 inside that
same image on the target GPU. Do not reuse the engine from step 3: the
benchmark pins TensorRT 11.2.1.2 (26.08), while production uses 26.11.
Keep the benchmark engine separate, then supply an explicit bitrate and a new
output directory:

```bash
python3.12 -m benchmarks step build
mkdir -p models/engines/benchmark artefacts
docker run --rm --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/app/models" \
  trtvideo:benchmark build-engine models/onnx/model_720p_fp16.onnx \
  -o models/engines/benchmark/model_720p.engine

docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/app/models" \
  -v "$PWD/videos:/app/videos" \
  -v "$PWD/artefacts:/app/artefacts" \
  trtvideo:benchmark benchmark-trtvideo \
  --engine models/engines/benchmark/model_720p.engine \
  --input videos/input.mp4 \
  --bitrate-mbps 35 \
  --output-dir artefacts/manual-run \
  --json -
```

Progress is written to `stderr`, so `--json -` keeps `stdout` suitable for
machine-readable JSON. Per-stage timings are collected separately with
`trtvideo --profile` or `trtvideo --profile-json` and are not treated as the
end-to-end benchmark. In a stage profile, `gpu_peak_mem_mb: null` means the
peak was not measured, not zero. Use benchmark NVML samples for peak VRAM.

See the [timing contract](benchmarks/methodology.md#timing-contract) for what
counts toward FPS, and the [results checklist](benchmarks/GPU_RUNBOOK.md#results)
for the artifacts required to publish a comparison.

## CLI Reference

Production image commands:

```bash
trtvideo
trtvideo --version
trtvideo doctor
trtvideo compatibility-check # static ONNX
trtvideo compatibility-report
trtvideo prepare-compatibility-input
trtvideo build-engine
```

The model-tools image built from this source additionally enables checkpoint
and dynamic ONNX compatibility checks and provides:

```bash
trtvideo demo
trtvideo export-onnx
trtvideo prepare-onnx
```

The internal benchmark image additionally provides:

```bash
benchmark-trtvideo
```

The standalone aliases `build-engine` and `prepare-compatibility-input` work
in both images. Use model-tools for `export-onnx` and `prepare-onnx`, whether
standalone or as subcommands. Prefer `--model-path` and `--output-dir`;
`--model_path` and `--output_dir` are retained as aliases. The model tools write
progress and results to stdout, and errors and warnings to stderr. `--quiet`
suppresses progress without disabling reports or errors. Check the exit code
for success.

Use `--help` to view all arguments:

```bash
docker run --rm trtvideo:latest trtvideo --help
docker run --rm trtvideo:latest trtvideo doctor --help
docker run --rm trtvideo:latest trtvideo compatibility-check --help
docker run --rm trtvideo:latest trtvideo compatibility-report --help
docker run --rm trtvideo:latest trtvideo prepare-compatibility-input --help
docker run --rm trtvideo:benchmark benchmark-trtvideo --help
docker run --rm trtvideo:model-tools trtvideo demo --help
docker run --rm trtvideo:model-tools trtvideo export-onnx --help
docker run --rm trtvideo:model-tools trtvideo prepare-onnx --help
docker run --rm trtvideo:latest trtvideo build-engine --help
```

## Encoding

Select the NVENC codec with `--codec h264|hevc`.

Without `--bitrate-mbps`, the pipeline estimates target bitrate from the source
video bitrate:

```text
source_bitrate * (pixel_ratio * fps_ratio) ** 0.6
```

This reduces the risk of unexpectedly large output after upscaling. An
explicit `--bitrate-mbps` sets the target video bitrate, not the exact file
size. Actual bitrate can vary, particularly for short clips. Other streams
and container overhead also contribute to the file size.

If `ffprobe` cannot determine the source bitrate or the estimate does not fit
NVENC's two-second VBV buffer, set `--bitrate-mbps` explicitly. The target must
be between 1 and 2,147,483,647 bits per second. The pipeline does not silently
cap the estimate.

## Media Contract

The default path handles 8-bit SDR `yuv420p`/`nv12`, including full-range
4:2:0 reported by FFmpeg as `yuvj420p`. No range conversion is needed before
passing such a source to trtvideo. NV12/RGB conversion uses the selected SDR
matrix and range, and the output receives explicit color tags. For limited-range
BT.709 with dense FP32 model bindings, trtvideo automatically uses fused CUDA
kernels when supported; other SDR conversions continue to use CV-CUDA.

For SDR, `left` and `center` input chroma positions are supported. Both use
nearest-neighbor expansion of each 4:2:0 sample to a 2×2 block, also used
when the position is unspecified. Explicitly different positions need
resampling first. Output chroma is averaged over each block and signalled
as `center`. This does not change HDR preservation or tone mapping.

For HDR, choose `--hdr-mode preserve` or `--hdr-mode tonemap` explicitly.
Input must be progressive HEVC
Main10, 4:2:0, with explicit BT.2020 non-constant-luminance matrix, PQ or HLG,
full or limited range, and left or top-left chroma. Preserve output is HEVC Main10 in MP4
or MKV. For example, for a model trained to operate on PQ-encoded BT.2020 RGB:

```bash
build-engine model.onnx --model-color-domain bt2020-pq
trtvideo --input hdr10.mp4 --engine model.engine --hdr-mode preserve --output enhanced.mp4
```

An SDR super-resolution model is **not** an HDR model just because it accepts
FP16/FP32. Declare a domain only when the model supports it; see the
[model contract](docs/MODEL_CONTRACT.md). Missing or mismatched HDR declarations,
dynamic HDR10+, Dolby Vision, interlaced or changing sequences are rejected.
`--max-frames` limits the pictures processed, not the initial scan of compressed
HDR headers: a later message may supply or contradict the metadata for the clip.
When present, mastering-display metadata is preserved and content-light levels
are recomputed from the actual encoded output; absent metadata is not invented.

To use a regular SDR model on HDR footage, choose `tonemap`. It maps HDR to
100-nit BT.709 **before inference**; output is 8-bit limited-range SDR without
HDR metadata (H.264 by default, or `--codec hevc`). No automatic HDR fallback
or display-specific tuning is applied.

```bash
trtvideo --input hdr10.mp4 --engine sdr.engine --hdr-mode tonemap --output sdr.mp4
```

For the SDR input path, supported matrix tags are `bt709`, `bt470bg` and `smpte170m` (BT.601), and
`bt2020nc` (non-constant luminance). Only missing or unspecified metadata
uses the SD/HD defaults. Explicitly unsupported matrices such as `bt2020c`
or `smpte240m` are rejected before engine initialization; convert the source
to a supported SDR space rather than just changing its tags.

## Quality Checks

From a checkout, run `make build-dev` and `make check`; neither requires
a GPU. Use `make format` to apply Ruff's import sorting and formatting;
`make lint` checks formatting without changing files. See the [quality gate](docs/TESTING.md#quality-gate) for coverage
and the [contributor guide](CONTRIBUTING.md#development-workflow) for running one test.

## License

The source code and documentation in this repository are licensed under the
[Apache License 2.0](LICENSE). Third-party dependencies, model weights, and
media assets retain their own licenses and are not relicensed by this project.
See the audited [distribution boundary](docs/LICENSING.md) and
[third-party notices](THIRD_PARTY_NOTICES.md).
