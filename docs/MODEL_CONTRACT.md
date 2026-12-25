# Model Contract

This page describes `main`. For the published `v0.7.0` images, use the
[contract and commands at that tag](https://github.com/egor-fedorov/trtvideo/blob/v0.7.0/docs/MODEL_CONTRACT.md).
That release uses TensorRT's `26.06-py3` base and standalone `build-engine`;
`main` uses `26.11-py3` and also exposes it as `trtvideo build-engine`.
The HDR declarations and processing modes below are not in `v0.7.0`.
Use the same image tag (or its digest) for every step of a
compatibility report, including export, engine build, processing and resume.
Do not combine a released image with artifacts prepared by a different checkout.

An SDR checkpoint is not an HDR model just because its bindings accept floats.
During `build-engine`, repeat `--model-color-domain` for the RGB domains the
model author supports on **both** input and output: `sdr`, `bt2020-pq`, or
`bt2020-hlg`. The latter two mean transfer-encoded BT.2020 RGB in [0, 1],
not linear luminance, and are independent declarations. No flag or a legacy
engine means SDR only. A declaration is stored in the engine's SHA-256-bound
JSON sidecar and is not a certification of perceptual quality.
Compatibility reports check SDR BT.709 only: an explicit declaration must
include `sdr`. A successful report does not validate any declared HDR domains.

This document defines the model boundary supported by the current production
video runtime. It separates structural compatibility, source-export
conformance, and published validation. Passing one layer does not imply that
the later layers pass.

## Runtime Contract

The production runtime accepts a TensorRT engine with this contract:

| Property | Requirement |
|---|---|
| Task | Per-frame spatial processing, including super-resolution or same-size restoration; no temporal state |
| I/O count | Exactly one runtime input and one output. `build-engine` checks this after ONNX parsing, before compilation. Constant weights do not count as runtime inputs. |
| Layout | RGB NCHW with linear TensorRT I/O |
| Shape | `[1, 3, H, W] -> [1, 3, scale*H, scale*W]` |
| Batch | Static batch 1 |
| Spatial dimensions | Static, positive, and matched to the decoded input |
| Scale | Uniform positive integer in both spatial dimensions |
| Binding dtype | FP32 or FP16, independently for input and output |
| Value range | Normalized RGB in `[0, 1]` |
| Execution | Full-frame only; no tiling |

The runtime infers scale from the tensor shapes, but compatibility status
belongs to a **model**, not to a scale. The demo and the two benchmark-validated
models use 2x. The 1x H.264 artifact-removal model `1xDeH264_realplksr` has an
accepted [community report (#24)](https://github.com/egor-fedorov/trtvideo/issues/24),
not a benchmark validation. See the [matrix](../README.md#compatibility-matrix)
for the evidence behind each model.

One static engine is required for each input resolution. `build-engine` can
compile a dynamic ONNX graph with an optimization profile, but the production
runtime does not select dynamic shapes or resize its buffers. A dynamic engine
is not currently usable for video processing.

TensorRT binding dtype and internal graph precision are separate. CV-CUDA
0.19 supports true FP16 buffers at the engine boundary. You do not have to
change your model's input or output to run FP16 operations: the standard
checkpoint preparation path retains FP32 bindings around a mixed-FP16 graph:

```text
FP32 RGB input -> mixed-FP16 ONNX graph -> FP32 RGB output
```

`prepare-onnx --precision fp16` preserves each original binding independently.
An FP32 input with an FP16 output stays that way. A cast back to FP32 restores
the interface, not precision lost inside the graph.
`build-engine` compiles the types encoded in ONNX; it does not apply a separate
FP16 builder flag.

The model never receives YUV code values. The SDR pipeline decodes
NV12, expands limited-range input when required, converts it to RGB, normalizes
it to `[0, 1]`, and writes NCHW tensors. Output is converted back through the
declared video color contract. A model should not implement its own limited-
range expansion or YUV conversion.

### Engine Color Declaration

`--engine` always selects the engine. Before loading it, `trtvideo` reads
`<engine>.json` if present. If the builder wrote it elsewhere with
`build-engine --manifest PATH`, pass `trtvideo --engine-manifest PATH`.
An explicitly selected file must exist and be readable; there is no fallback.

With no default sidecar, or with a legacy manifest without `model_color_domains`,
the runtime assumes `sdr`: ordinary SDR and HDR-to-SDR tonemapping can use
that engine. HDR preservation requires a declaration matching the source
transfer (`bt2020-pq` or `bt2020-hlg`). Whenever domains are declared, the
runtime verifies `engine_sha256` against the actual engine bytes and rejects a
mismatch, even for SDR. Moving or renaming the manifest does not change this check.

## One-Command Compatibility Check

Use the published model-tools image for the normal community-report path. An
input clip is optional: by default the command downloads, hash-checks, and
prepares the same pinned Jacqueville live-action source used by the demo.

The Python distribution includes these commands, but installing a wheel
does not supply the image identity needed for public evidence.
`trtvideo compatibility-check` (including `--dry-run`) requires a trtvideo
image; native video processing does not. You can run
`trtvideo prepare-compatibility-input` natively with FFmpeg and ffprobe.

For example, with `BSRGANx2.pth` in your working directory, run the
following command. Replace `vX.Y.Z` with an immutable published version;
for another model, replace its filename, name, source and license too.

```bash
IMAGE=ghcr.io/egor-fedorov/trtvideo-model-tools:vX.Y.Z

docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -v "$PWD:/work" \
  --workdir /work \
  "$IMAGE" trtvideo compatibility-check \
  --checkpoint BSRGANx2.pth \
  --model-name BSRGANx2 \
  --model-source https://openmodeldb.info/models/2x-BSRGAN \
  --model-license Apache-2.0 \
  --output-dir compatibility-report
```

The terminal and `--dry-run` show the actual paths used for execution. In the
example above they are relative to the bind mount, so they also work from the
host directory. Absolute paths, including home directories, are fine too.

The generated `commands.txt` and issue body preserve the flags and filenames
but use a portable layout. To replay those commands from a new directory, put
the source model under `models/` (keep external ONNX weights alongside it at
their original relative paths), and any custom input under `videos/`.
Generated files go under `compatibility-report/`. Filenames are public: do
not include private information in them. The local resume journal contains
the original paths and GPU identity; do not attach it to the issue.

The immutable image identity is embedded at release build time; no
`TRTVIDEO_IMAGE_REF` override is needed. The command announces a 10-30 minute
model/GPU-dependent estimate, streams child output, prints a fixed `N/total`
step bar, and emits an append-only heartbeat every 30 seconds. It writes the
command log automatically and retains the prepared input, ONNX, conformance
evidence, engine and sidecar, timing cache, processed MP4, JSON report, and
issue-ready Markdown.

After reviewing the generated Markdown, submit it without re-entering the
evidence into the browser form:

```bash
gh issue create \
  --repo egor-fedorov/trtvideo \
  --title "[Model]: BSRGANx2" \
  --label "model compatibility" \
  --body-file compatibility-report/model-compatibility-issue.md
```

The output directory can have missing parents. `doctor` checks the nearest
existing directory before the workflow creates the workspace. Do not start
another check or resume in a workspace that is in use.

`--dry-run` prints the complete plan without creating the output directory,
downloading media, running `doctor`, or using the GPU. `--resume` always reruns
`doctor`, then accepts the journal only when the model/input identities,
commands, parameters, image revision, and GPU/driver/TensorRT fingerprint match. The
local journal binds the physical GPU UUID, not just its name or ordinal; the
public report does not expose it. Use a new directory for older journals that
checked the parent instead of the workspace with `doctor --disk-path`.
Generated files are hash-checked; changing one invalidates that step and all downstream
steps. A failed final validation retains its diagnostic JSON and Markdown;
`--resume` replaces them while retrying that unfinished tail. User-supplied
checkpoints, ONNX files, external weights, and input videos are never deleted.

For ONNX with external data, mount the model directory, not just the
`.onnx` file. Keep referenced weights at their original relative paths inside
that directory. Changing a source weight, even without changing the graph,
requires a fresh `--output-dir`. Changing a generated weight instead reruns
its producing step. Journals from before external-data tracking also require
a fresh directory.

For an existing ONNX graph, replace `--checkpoint` with `--onnx`. A fully static
graph supplies its own input resolution and is passed directly to
`build-engine`, and this route works in the narrower production image. A dynamic
graph is prepared as mixed FP16 in model-tools, including graphs with a
dynamic batch or output only. Fixed dimensions take precedence over the
default 1280x720 clip. A repeated dimension name must have the same value
within each tensor. For example, `[1, 3, side, side]` requires
a square input. Without a fixed side, the default clip is 720x720.
Different symbols and unnamed dimensions do not impose equality. Some
upscalers reuse the labels `height` and `width` on their output, so matching
labels across tensors do not establish a 1x scale.

Pass `--scale N`
when neither corresponding input/output dimensions nor scale metadata
establish a uniform positive integer scale. The checker reads `trtvideo.scale` and
also accepts the older `trtvideo.upscale_scale` spelling. If both are present,
they must agree. A custom `--input` must be SDR BT.709, is
normalized to the media contract at its native resolution, and must match
all dimension constraints, even in `--dry-run`. HDR and non-BT.709 inputs are rejected rather than
silently relabeled.

The production image rejects checkpoint and dynamic-ONNX compatibility checks
with a precise model-tools instruction. Static ONNX needs no PyTorch, Spandrel,
ONNX Runtime, or graph conversion and therefore remains available there.

For the static-ONNX route, change the image and source argument while retaining
the other metadata and mount arguments from the command above:

```bash
IMAGE=ghcr.io/egor-fedorov/trtvideo:vX.Y.Z

docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" \
  --workdir /work \
  "$IMAGE" trtvideo compatibility-check \
  --onnx models/onnx/model.onnx \
  --model-name 2xExampleModel \
  --model-source https://example.org/models/2xExampleModel \
  --model-license Apache-2.0 \
  --output-dir compatibility-report
```

## Manual Low-Level Workflow

### Prepare The Compatibility Input

The default source does not need to be found or downloaded manually. This
low-level command downloads the pinned Jacqueville source, verifies its size and
SHA256, creates a 120-frame H.264/AAC SDR input, fully decodes it, checks its
timestamps and media metadata, and writes a hash-bound attribution manifest:

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" \
  --workdir /work \
  trtvideo:latest trtvideo prepare-compatibility-input \
  --output videos/compatibility-input.mp4 \
  --manifest videos/compatibility-input.json
```

Add `--input videos/custom.mp4 --size WIDTHxHEIGHT` to normalize a custom
SDR BT.709 source instead. The command never overwrites or deletes that source.

### Prepare A Source Checkpoint

`export-onnx` accepts an image-to-image `.pth` checkpoint recognized by
Spandrel. Build both local images first:

```bash
make build-model-tools
make build
```

From the checkout, put your checkpoint at `models/pretrained/model.pth`
(or change `--model-path`). The host user must be able to write to `models/`.
Export one static FP32 ONNX variant and its source-conformance report:

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/app/models" \
  trtvideo:model-tools trtvideo export-onnx \
  --model-path models/pretrained/model.pth \
  --output-dir models/onnx \
  --name model \
  --size 1280x720
```

Use a basename for `--name` and repeat `--size` only for distinct resolutions.
The exporter prepares all sizes privately before publishing external weights,
graphs and finally the conformance report. A failed export or rename preserves
the previous files. Existing external weights are reused only if their content
matches. Keep `--conformance-report` separate from the checkpoint and graphs.

Create the tested mixed-FP16 graph while retaining FP32 bindings:

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/app/models" \
  trtvideo:model-tools trtvideo prepare-onnx \
  models/onnx/model_720p.onnx \
  --output-dir models/onnx \
  --precision fp16
```

Compile the static engine on the target GPU:

```bash
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/app/models" \
  trtvideo:latest trtvideo build-engine \
  models/onnx/model_720p_fp16.onnx \
  --output models/engines/model_720p.engine \
  --timing-cache models/cache/trt.cache
```

TensorRT engines are tied to the TensorRT runtime and GPU class. Rebuild the
engine after moving to an incompatible image or GPU. Keep the generated
`.engine.json` sidecar with compatibility evidence, but do not commit the engine
or model weights.

### Start From Existing ONNX

An existing ONNX file can skip `export-onnx`. It must already represent the RGB
contract above. `prepare-onnx` uses the same shape and scale rules as
`compatibility-check`. There is no implicit 2x scale. For example, prepare a dynamic 2x
graph as follows:

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/models:/app/models" \
  trtvideo:model-tools trtvideo prepare-onnx \
  models/onnx/model.onnx \
  --output-dir models/onnx \
  --size 1280x720 \
  --scale 2 \
  --precision fp16
```

Without `--size`, `prepare-onnx` uses 1280x720 and 1920x1080 presets, or
720x720 and 1080x1080 for a square graph with no fixed side. An explicit
size that violates a dimension constraint is rejected, not resized.

For a static graph, `prepare-onnx --precision fp16` only rewrites precision. If
the graph is already static with the intended precision and bindings, pass it
directly to `build-engine`.

ONNX nodes may be unnamed. Before FP16 conversion, `prepare-onnx` assigns
unique names to those nodes in memory so that generated casts have distinct
outputs. Existing node names and the source file are unchanged. The saved
graph must match the static input and output names, shapes and types. Demo
and benchmark preparation refresh older FP16 conversions once. Check the
graph hash before reusing a compiled engine; a policy change alone does
not change the engine inputs.

When preparation produces an ONNX file, keep the accompanying
`<output>.onnx.prepare.json` beside it until the engine is built. It records
the input and output bundle identities, resolution, scale and precision.
Preparation runs the full ONNX checker and strict shape inference with data
propagation before publishing each graph and receipt. For example, a
`Resize` that takes its target size from `Shape(input)` cannot satisfy
`--scale 2`. A detected conflict leaves the previous pair intact, including
when the conflict appears after FP16 conversion.

The scale in the receipt is the target, not proof of execution. ONNX cannot
infer every shape, especially for custom operators. The builder checks the
TensorRT network dimensions against the receipt before compiling.

Variant filenames encode input size and precision, not scale. To prepare
another scale, choose a different `--output-dir`. For example, a request
for 2x cannot replace a prepared 1x graph at the same path. The static graph
dimensions must agree with the receipt and requested scale. For dynamic
sources, the existing graph and weights must match their preparation
receipt before refreshing the same target. Use a new directory if the
receipt is missing or stale. Use separate directories for different
models with the same filename and scale as well.

When rebuilding, the engine, requested timing cache and optional manifest
are staged before replacing the previous files. A cache serialization or
publication error does not invalidate a previously successful build.

Use the same visible `--gpu-id` for building and processing. The engine
sidecar records the builder's GPU UUID, name, compute capability and CUDA
runtime version in addition to TensorRT. These identify the local build;
the UUID is not included in community report summaries. A requested timing cache
has its own `<cache>.json` receipt binding its bytes to this GPU, stack,
`builder_optimization_level` and `workspace_limit_bytes`, not to a single
model. Changing `--opt-level` or `--workspace-gib` starts a fresh cache.
Legacy receipts without the settings also start fresh on the next build;
`--fresh-timing-cache` explicitly ignores an existing cache on rebuild.
Older compatibility journals that recorded a different build command cannot
be resumed with this version: start in a new output directory.

`build-engine` checks the prepared bundle and copies the evidence into
`.engine.json`; a stale preparation manifest is an error. To link a dynamic
original to a mixed-precision build, pass `--size` and `--precision` in the
same preparation command, as above.

This route cannot prove equivalence to a source checkpoint because there is no
PyTorch reference. `prepare-onnx` changes shape metadata and precision; it does
not certify the model's RGB semantics. A successful build and video smoke test
may support a `community-reported` entry, but they do not by themselves qualify
the model as `validated`. Promotion would require a publication protocol that
also records the existing ONNX model's provenance.

### Export-Conformance Gate

Before full-size export, `export-onnx` creates a deterministic normalized RGB
probe with shape `[1, 3, 16, 16]`. It runs the probe through:

1. the original source checkpoint in PyTorch FP32;
2. an FP32 ONNX graph in ONNX Runtime CPU.

The gate requires matching output shape, finite values, and all of these
numerical thresholds:

| Metric | Requirement |
|---|---:|
| Maximum absolute error | `<= 0.0001` |
| RMSE | `<= 0.00001` |
| PSNR | `>= 80 dB` |

Cached exports and public compatibility reports apply the same checks to the
recorded metrics: all five must be finite numbers, and maximum absolute error,
mean absolute error, RMSE, and relative L2 error must be non-negative.

The exporter also rejects the incompatible `SpaceToDepth` lowering for
PyTorch `pixel_unshuffle`. It infers the uniform integer scale from the source
probe and requires every requested full-size ONNX graph to preserve that scale.
Successful evidence records the scale, source checkpoint SHA256 and size,
deterministic probe identity, tool versions, metrics, and the SHA256 and size of
every exported FP32 ONNX file. The report is written as
`NAME.export-conformance.json` only after all requested exports succeed.

Benchmark asset verification treats the report as a cache contract. A changed
checkpoint, exporter toolchain, probe contract, or ONNX file invalidates it and
requires a fresh export. The conformance step is CPU-only and is never included
in video benchmark timing.

Common failures should be interpreted as follows:

| Failure | Meaning and action |
|---|---|
| `Expected an image-to-image model` | Spandrel did not load a compatible image model. Confirm the checkpoint format and Spandrel support. |
| `SpaceToDepth` or `pixel_unshuffle` error | The ONNX lowering changes channel order. Do not bypass it; fix or extend the exporter. |
| `Export probe shape mismatch` | ONNX and the source model disagree on output shape. Inspect export lowering and model scale. |
| `non-finite values` | The source or exported graph produced NaN/Inf for the deterministic probe. |
| `max_abs`, `RMSE`, or `PSNR` failure | The exported graph is not numerically equivalent under the declared threshold. Inspect unsupported or incorrectly lowered operations. |
| `source model identity`, `tool versions`, or `ONNX identities do not match` | Cached evidence is stale. Re-run `export-onnx` with the current checkpoint and image. |
| TensorRT `ONNX Parse Error` | ONNX Runtime accepted the graph, but TensorRT does not support or parse it. This is an engine-build failure after export conformance. |

Do not relax thresholds only to make a model pass. A model-specific tolerance
requires a reviewed contract change and independent output-quality evidence.

### Smoke-Test The Engine

First verify the static environment:

```bash
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" \
  --workdir /work \
  trtvideo:latest trtvideo doctor --disk-path .
```

Then process a short sample whose resolution matches the engine. This example
uses the builder's default sidecar explicitly; omit the `--engine-manifest`
line for automatic lookup, or change its path if you used `build-engine --manifest`:

```bash
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" \
  --workdir /work \
  trtvideo:latest trtvideo \
  --engine models/engines/model_720p.engine \
  --engine-manifest models/engines/model_720p.engine.json \
  --input videos/compatibility-input.mp4 \
  --output videos/output-1440p.mp4 \
  --max-frames 120
```

A process exit code is not enough. Fully decode the output and inspect frame
count, resolution, timestamps, pixel format, color range/space/transfer/
primaries, bitrate, and duration as described in
the [testing contract](TESTING.md). The SDR report inspects the actual video
track, not attached cover art. It accepts both limited-range 4:2:0 and
full-range 4:2:0 with matching output tags; the canonical benchmark fixture
remains limited-range BT.709.

### Build A Submission Bundle Manually

The one-command workflow above is preferred. For diagnosis or a nonstandard
workflow, keep the exact export, preparation, engine-build, and smoke-test
commands in a UTF-8 text file as they are run. After the output exists, one
production-image command checks the existing evidence, runs `doctor`, fully
decodes and probes the output, removes local paths from structured evidence,
and writes both JSON and an issue-ready Markdown body:

```bash
IMAGE=ghcr.io/egor-fedorov/trtvideo:vX.Y.Z

docker pull "$IMAGE"
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e TRTVIDEO_IMAGE_REF="$IMAGE" \
  -v "$PWD:/work" \
  --workdir /work \
  "$IMAGE" \
  trtvideo compatibility-report \
  --model-name 2xExampleModel \
  --model-source https://example.org/models/2xExampleModel \
  --model-license Apache-2.0 \
  --source-format checkpoint \
  --source-artifact models/pretrained/model.pth \
  --export-conformance models/onnx/model.export-conformance.json \
  --engine models/engines/model_720p.engine \
  --input videos/compatibility-input.mp4 \
  --input-manifest videos/compatibility-input.json \
  --processed-output videos/output-1440p.mp4 \
  --expected-frames 120 \
  --commands-file compatibility-commands.txt \
  --output-dir compatibility-report
```

Replace `vX.Y.Z` with a published immutable release tag or use the published
image digest. Untagged references and moving aliases such as `latest` and
`main` are rejected. Only a digest pins the image contents.

Use distinct input and processed output files, even for 1x restoration.
Hard links and symlinks to the input do not count as separate files. If
distinct files have identical hashes, review the commands and the output
before submitting; the report includes a warning.

Keep `model-compatibility-report.json` and `model-compatibility-issue.md`
separate from all inputs, including the command log and workflow journal.
The reporter protects the external weights declared by a supplied ONNX
graph and by every adjacent checkpoint export listed in the conformance
report, even if another weight file is missing. Overlapping destinations,
including links, are rejected. If the reporter cannot identify all input
paths, it refuses to replace existing reports. Use a fresh `--output-dir`
to collect diagnostics for an invalid result. If publishing either document
fails, the previous pair is restored.

`smoke_evidence: manual` means the reporter inspected existing files, not
that it ran inference. `compatibility-check` passes its journal via
`--workflow-state`. The reporter matches the resolved workspace-relative
path, size and SHA256 of the input, engine and output against completed
steps before recording `smoke_evidence: compatibility-check`. You can mix
absolute and relative paths to the same files. A journal mismatch makes
the report invalid and leaves `smoke_evidence: unverified` without changing
the media validation results.

When both environments identify the image reference, repository revision
or GPU index, the report warns about differences without including private
journal values. These warnings alone do not invalidate a report. Matching
files demonstrate local consistency, not which device ran inference. Do
not upload the journal: it contains private paths and device details.

For an existing ONNX model, use `--source-format onnx` and omit
`--export-conformance`. The report records that source-checkpoint equivalence is
unavailable without treating it as a failed community report.

The report must link the claimed ONNX (or a specific conformance-checked
checkpoint export) to the ONNX used by the builder. A matching filename or
tensor shape is not enough. For older engine manifests, a matching graph
SHA256 is sufficient only for a demonstrably single-file, direct build. If
the source used external weights or was converted without preparation
evidence, rerun the missing preparation/build steps. Alternatively, report
the actual build input as an ONNX source, not as the original model.

`--input-manifest` is optional for manually prepared media. When supplied, the
report verifies that it hashes the actual input and carries the pinned fixture's
license attribution; `compatibility-check` always supplies it.

The command exits with status 2 when evidence is incomplete or inconsistent but
still writes both files for diagnosis. Review the Markdown before publishing it;
the command rejects common credentials, host home paths, GPU UUIDs, and SSH host
identities, but automated screening cannot prove that arbitrary command text is
safe. Submit the valid body from the host with:

```bash
gh issue create \
  --repo egor-fedorov/trtvideo \
  --title "[Model]: 2xExampleModel" \
  --label "model compatibility" \
  --body-file compatibility-report/model-compatibility-issue.md
```

## Compatibility Status

The public matrix in [`README.md`](../README.md#compatibility-matrix) uses only
these statuses:

- `validated`: a privacy-reviewed published run binds model and engine
  identities and passes shared-input TensorRT inference and decoded
  product-output quality gates;
- `community-reported`: a public issue contains enough immutable identity,
  environment, command, engine-sidecar, and output evidence to reproduce a
  successful run, but the publication protocol has not been completed;
- `untested`: no accepted evidence exists.

For a new model, run [`trtvideo compatibility-check`](#one-command-compatibility-check)
and file the generated issue body. Use the low-level `compatibility-report`
when you [already have the artifacts](#build-a-submission-bundle-manually).
For an unsuccessful experiment, you can describe the failed step in the
[model compatibility form](https://github.com/egor-fedorov/trtvideo/issues/new?template=model_compatibility.yml).
An issue must not contain proprietary weights, private media, credentials,
hostnames, absolute host paths, or GPU UUIDs. A maintainer reviews the evidence
before changing the matrix; opening an issue does not assign a status
automatically.

The reporter does not need to open a second pull request. After a successful
review, the maintainer applies the
`community-reported` label and opens the focused matrix update with the issue as
its evidence link. Failed or incomplete reports remain useful compatibility
evidence but do not create a matrix row. The complete triage procedure is
documented in [`CONTRIBUTING.md`](../CONTRIBUTING.md#report-model-compatibility).

The current benchmark preparation path also requires source-export conformance
for its `.pth` checkpoints. That preflight protects the model conversion path,
but the public status is grounded in the published runtime and product-output
evidence. The complete protocol for promoting a model to `validated` is the
benchmark quality contract in
[`benchmarks/methodology.md`](../benchmarks/methodology.md).
