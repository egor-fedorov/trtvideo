# GPU Benchmark Runbook

This runbook is the operational entrypoint for benchmark work on one physical
NVIDIA GPU. The benchmark contract and validity rules are defined in
[`methodology.md`](methodology.md); this file explains how to execute them.

Run every command from the repository root.

## Requirements

The host must provide:

- Docker with GPU access;
- GNU Make and Git;
- Python `>=3.10,<3.13` for the host coordinator;
- enough disk space for the production, benchmark, vstrt, and pinned TAS
  images when competitor workflows are selected;
- space for the 168 MiB canonical source, prepared clips, models, engines, and
  workflow artifacts.

Host coordinators use standard-library Python plus pure-Python helpers from
the checkout. The launcher and host Make targets add `src/` to `PYTHONPATH`
automatically; do not install `trtvideo` or GPU dependencies on the host.

Use `HOST_PYTHON` when `python3` is not the intended interpreter:

```bash
HOST_PYTHON=/usr/bin/python3.12 \
  benchmarks/bin/run-benchmark.sh comparative
```

An actual workflow requires a clean committed worktree. Docker images,
workflow state, quality evidence, and campaigns are tied to that revision.
`--dry-run` does not require Git state, Docker, or a GPU.

Before a publishable run, record the driver, GPU, power limit, clocks, and
thermal state. Keep the same physical GPU and power policy for every product in
one comparison. The workflow checks measured NVML validity but does not change
the host power limit.

## Goal Interface

Choose the result you need. With no filters, one command processes both
canonical models at both input resolutions:

```bash
benchmarks/bin/run-benchmark.sh project
benchmarks/bin/run-benchmark.sh comparative
benchmarks/bin/run-benchmark.sh tuned
benchmarks/bin/run-benchmark.sh diagnostics
```

The coordinator reads [`workflows/canonical.json`](workflows/canonical.json)
and performs the complete ordered lifecycle:

| Goal | Complete lifecycle |
|---|---|
| `project` | Build project images, prepare/verify assets, build TRT11 engines, smoke, then project-only regression campaigns |
| `comparative` | Build trtvideo/vstrt/TAS images and project/TAS engines, smoke every product, run quality gates, then rotated comparative campaigns |
| `tuned` | Build and smoke the full matrix, sweep declared candidates, validate selected winners, run final campaigns, then verify both-resolution evidence |
| `diagnostics` | Build project images and TRT11 engines, smoke, run `trtexec` ceilings, and capture the canonical SPAN 1080p Nsight trace when selected |

For a comparison at the pinned upstreams' default scheduling settings, choose
`comparative`. To reproduce the published winner selection, choose `tuned`.

Tuned search and selection rules come from the workload-specific contracts
under [`tuning/`](tuning/). vs-mlrt uses one-run stream reconnaissance with an
early-stop sentinel; TAS uses the four CPU/NVDEC x FFmpeg/neLux I/O choices,
with quality checked before performance search. The three strongest eligible
points (or all remaining points if fewer) are confirmed independently over
1000 frames. The workflow retains disqualifications, runs exact-profile winner
quality, and verifies both resolutions before publication. If vs-mlrt stream 8
is still materially improving, expand the contract instead of publishing a
boundary winner. TAS has no stream axis or stream-based early stop.

Do not resume tuned artifacts created with an older search contract. Start the
complete tuned workflow in an empty tuned artifact namespace after changing the
search range, stage budgets, completion rule, selection rule, or repository
revision. This includes the participant change from VSGAN to TAS: do not
resume a VSGAN campaign or reuse its measured rounds as TAS evidence. Archive
the previous raw namespace before starting; published historical JSON/SVG
snapshots remain unchanged.

Preflight reuse and sweep startup probe the live CPU/GPU contract before any
search measurement. Driver, GPU configuration, power limit, persistence mode,
or CPU changes require fresh preflight and search evidence; old preflight
reports without that snapshot are not reusable. Identical hardware fields do
not prove the same physical server, so do not resume a session after moving
hosts. The probe does not run inference or alter the measured process timer.

The controlled project/vs-mlrt benchmark base is TensorRT `26.08-py3`
(`11.2.1.2`), not the production image used by `make build`. Rebuild
the project engines on each benchmark GPU; vs-mlrt shares those engines, while
TAS still uses its native builder. The default project timing cache is now
`models/cache/benchmark-trt11.2.1.2.cache`; do not point `TRT_TIMING_CACHE` at
an older runtime's cache. Preserve old files instead of rewriting their metadata.
After the runtime upgrade, rerun quality gates and `diagnostics` as well as
`tuned`. Earlier TensorRT 11.0 traces and inference ceilings do not describe
the updated runtime. Verify the target driver's compatibility with `doctor`
and short GPU runs before committing to long measurements.

After changing `uv.lock`, check the benchmark image itself, not just production:
run `make -C benchmarks build`, then
`docker run --rm --gpus all trtvideo:benchmark trtvideo doctor`.
Build a SPAN 720p engine in that image on the target GPU and run a short Madrid
clip through it. A decodable 1440p MP4 with the requested frame count exercises
NVDEC, CV-CUDA, TensorRT and NVENC together; successful imports alone do not.
This tests the project path, not competitor parity or publishable throughput.

For a new TAS integration, begin with a SPAN 720p smoke and its full quality
gates before renting a long campaign. Use `build-tas`, `build-tas-engine`, and
`run-tas` for low-level diagnosis; `TAS_ENGINE` supplies the separately built
engine, while `TAS_ARGS="--decode-method nvdec --writer nelux"` selects the I/O
path in tuned mode. Never bypass failed quality, allow backend fallback, or
enable TAS's no-output benchmark mode to obtain an FPS point.

## Selecting A Subset

Use a subset for debugging or a targeted regression:

```bash
benchmarks/bin/run-benchmark.sh project \
  --workload realesrgan \
  --variant 1080p

benchmarks/bin/run-benchmark.sh comparative \
  --workload span \
  --variant 720p

benchmarks/bin/run-benchmark.sh diagnostics \
  --workload span \
  --variant 1080p
```

Valid workload keys are `realesrgan` and `span`; valid variants are `720p` and
`1080p`. Omitting either filter selects all values.

A single-resolution tuned run is useful evidence but is not a publication
unit. The final tuned matrix check runs only when both resolutions of a
workload are selected.

To measure the SPAN 720p wrapper regression without running competitors:

```bash
benchmarks/bin/run-benchmark.sh project \
  --workload span \
  --variant 720p
```

After the run, inspect the median internal lifecycle intervals:

```bash
jq '.statistics.median_lifecycle_intervals_sec' \
  artefacts/benchmarks/project/liveaction_span_madrid-720p/suite.json
```

This diagnostic breakdown does not replace the suite's external end-to-end FPS
or make a project-only result comparative.

### Run Quality Gates Without A Campaign

To print the exact commands for either model at both resolutions, preview
its upstream-default workflow from the repository root:

```bash
benchmarks/bin/run-benchmark.sh comparative --workload realesrgan --dry-run
benchmarks/bin/run-benchmark.sh comparative --workload span --dry-run
```

Find **Run upstream-default quality gates** for the resolution you need. After
the builds, asset verification and smoke steps have passed on the target GPU,
run just the `make ... quality-gates` command printed under that heading. It
includes the manifest, variant, project engine, TAS engine, ONNX and profile.
For example, to see only the SPAN 720p plan:

```bash
benchmarks/bin/run-benchmark.sh comparative --workload span --variant 720p --dry-run
```

For just the shared-input and preprocessing checks, replace the target
`quality-gates` with `tensor-quality`, leaving its arguments unchanged. The full
gate also compares decoded product MP4s. Neither command starts an FPS
campaign or validates a tuned winner. To run the entire comparative workflow
for the selected subset instead, omit `--dry-run`.

## Preview

Always review an expensive plan first:

```bash
benchmarks/bin/run-benchmark.sh comparative --dry-run
```

The output lists every image build, asset operation, engine build, smoke,
quality gate, and campaign in execution order. It does not execute commands or
create workflow state.

Smoke runs validate complete decode, media structure, timestamps, color,
keyframes, and the declared encoder settings. They record but do not enforce
average bitrate because 120 frames are not a representative CBR averaging
window. Full campaigns and product-output quality gates retain the fixed 10%
bitrate tolerance.

Use another declarative matrix only when intentionally testing different
artifact paths:

```bash
benchmarks/bin/run-benchmark.sh project \
  --matrix benchmarks/workflows/canonical.json \
  --dry-run
```

## Resume And Recovery

After every successful high-level step, the coordinator atomically records
completion under:

```text
artefacts/benchmarks/workflows/
```

Resume the exact workflow after a transient failure:

```bash
benchmarks/bin/run-benchmark.sh comparative --resume
```

For tuned workflows, use `benchmarks/bin/run-benchmark.sh tuned --resume`. It resumes campaigns that already have an
immutable config and starts later campaign stages that had not yet begun. Do
not invoke `run-tuned-campaign` manually to bridge those two states.

The saved context includes the goal, profile, GPU id, matrix hash, repository
revision, and selected combinations. Resume rejects any mismatch and skips only
steps explicitly recorded as successful. It does not infer completion from
arbitrary files.

An unrecorded smoke attempt is short: resume moves its existing output to a
sibling `.retries/` directory and reruns it, even if a suite file was written.
Winner quality is resumed at the tensor or product stage. A successful stage
has a `stage-complete.json` receipt tied to the selection; resume verifies the
live preflight identity, selected profiles, reports and retained file hashes
before skipping it. An unfinished stage without a receipt is archived and
rerun. A changed receipt or evidence is an error, not permission to overwrite it.
Keep the archived attempts when transferring evidence.

Use `--state PATH` to isolate repeated experiments:

```bash
benchmarks/bin/run-benchmark.sh project \
  --workload span \
  --variant 1080p \
  --state artefacts/benchmarks/workflows/span-regression.json
```

Low-level campaign and tuned targets maintain their own append-only evidence.
If they request extra rounds, rerun the same goal with `--resume`. If a target
reports a partial output directory, remove only the directory named in that
error and resume.

Do not resume after changing source, the matrix, profile, or selected artifacts.
Commit the new state, rebuild from a clean revision, and start a separate
workflow. Existing published snapshots remain historical evidence and must not
be rewritten.

## Results

Raw benchmark artifacts are intentionally ignored by Git:

```text
artefacts/benchmarks/project/
artefacts/benchmarks/comparative/
artefacts/benchmarks/diagnostics/
artefacts/benchmarks/workflows/
```

Before publishing a comparative or tuned result, verify:

- every suite and campaign reports `valid` and `publishable`;
- shared-input inference and product-output reports are valid, and the
  preprocessing diagnostic is complete;
- retained MP4 files fully decode and the visual crop matrix is acceptable;
- engine, image, revision, workload-contract, and GPU identities match;
- no invalid thermal or competing-process reason was recorded;
- all compared products used the documented codec/rate-control contract;
- both resolutions exist when a tuned cross-resolution claim is made.

`trtexec` is a diagnostic inference ceiling, not a competitor row. Nsight
results describe pipeline scheduling and copies; profiler-affected FPS is not a
benchmark result.

Compact, privacy-reviewed publication snapshots belong in
[`results/`](results/README.md). Do not commit raw videos, tensors, profiler
traces, host identifiers, or model/engine files.

## Low-Level Troubleshooting

The goal coordinator delegates to benchmark Make targets. Use them directly
only to reproduce or debug one failed step:

```bash
make -C benchmarks help
```

Common examples:

```bash
make -C benchmarks verify \
  MANIFEST=benchmarks/workloads/liveaction_span_madrid.json

make -C benchmarks run-project \
  MANIFEST=benchmarks/workloads/liveaction_span_madrid.json \
  VARIANT=1080p \
  ENGINE=models/benchmarks/liveaction-span/engines/liveaction_span_1080p.engine

make -C benchmarks profile-nsight \
  MANIFEST=benchmarks/workloads/liveaction_span_madrid.json \
  VARIANT=1080p \
  ENGINE=models/benchmarks/liveaction-span/engines/liveaction_span_1080p.engine
```

Direct Make targets do not provide complete-matrix planning or top-level
resume state. Prefer `run-benchmark.sh` for normal benchmark operation.
