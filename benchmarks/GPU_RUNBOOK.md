# GPU Benchmark Runbook

This runbook is the operational entrypoint for benchmark work on one physical
NVIDIA GPU. The benchmark contract and validity rules are defined in
[`methodology.md`](methodology.md); this file explains how to execute them.

Run every command from the repository root.

## Requirements

The host must provide:

- Docker with GPU access;
- Git;
- Python `>=3.10,<3.13` for the host coordinator;
- enough disk space for the production, benchmark, vstrt, and pinned TAS
  images when competitor workflows are selected;
- space for the 168 MiB canonical source, prepared clips, models, engines, and
  workflow artifacts.

Host coordinators use standard-library Python plus pure-Python helpers from
the checkout. The host entrypoint includes the checkout's `src/`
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

On a multi-GPU host, select the host index with `--gpu-id N` on every step,
including engine builds. The coordinator exposes only that card, so device
`0` in the container commands is intentional. Before starting measurements,
watch a short vs-mlrt smoke with `nvidia-smi pmon -s u -d 1` on the host.
Check the GPU column for the `vspipe` and FFmpeg PIDs and encoder activity,
and match it to `environment.gpu.index` in the run manifest. Stop if the
placement differs or cannot be verified. Do not publish host PIDs or device IDs.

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
`models/cache/benchmark-trt11.2.1.2.cache`; do not point `--cache` at
an older runtime's cache. Preserve old files instead of rewriting their metadata.
After the runtime upgrade, rerun quality gates and `diagnostics` as well as
`tuned`. Earlier TensorRT 11.0 traces and inference ceilings do not describe
the updated runtime. Verify the target driver's compatibility with `doctor`
and short GPU runs before committing to long measurements.

After changing `uv.lock`, check the benchmark image itself, not just production:
run `python3.12 -m benchmarks step build`, then
`docker run --rm --gpus device=0 trtvideo:benchmark trtvideo doctor` (replace
`0` with the selected host index).
Build a SPAN 720p engine in that image on the target GPU and run a short Madrid
clip through it. A decodable 1440p MP4 with the requested frame count exercises
NVDEC, SDR conversion, TensorRT and NVENC together; successful imports alone do not.
This tests the project path, not competitor parity or publishable throughput.

For a new TAS integration, begin with a SPAN 720p smoke and its full quality
gates before renting a long campaign. Use `build-tas`, `build-tas-engine`, and
`run-tas` for low-level diagnosis. The matrix selects the separately built engine;
override it with `--tas-engine PATH` if needed. Use
`--profile tuned --decode-method nvdec --writer nelux` to select that I/O path. Never bypass failed quality, allow backend fallback, or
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

After the builds, asset verification and smoke steps have passed on the target GPU,
run the selected gate directly. For SPAN 720p:

```bash
python3.12 -m benchmarks step quality-gates --workload span --variant 720p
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

## Output Repeatability

A rotated campaign keeps its MP4s through aggregation. Allow about 2.8 GB
for nine 1000-frame runs at 60 Mbps and 24 fps, plus warmups, quality
outputs and any extra rounds. Inspect the project's actual conversion in
`measured.metrics.lifecycle.sdr_conversion` and the tensor reference's
`execution_profile.sdr_conversion`; a mismatch requires a fresh consistent run.

If a suite or campaign reports different decoded luma, preserve the entire
attempt. Inspect `luma-mismatch-*/comparison.json` in that directory for the
two output records, zero-based frame indices and metric paths. The per-frame
FFmpeg logs number frames from **one**. If an MP4 is missing or its SHA-256
has changed, the diagnostic cannot run; the mismatch still blocks publication.
Investigate before repeating the series, rather than dropping a slow or
visually different run. Do not combine old raw manifests without fingerprints
or SDR evidence with a new campaign.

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
revision, and selected combinations. Before doing any work, resume checks the
completed steps in order, including Docker image IDs and the hashes of recorded
outputs such as engines, suites and their run manifests. Before skipping a
completed comparative or tuned campaign, it verifies the config, event log,
quality reports and every round's run manifests against the campaign's hashes.
For tuned winners it first checks the link from `final-campaign.json` to the
selected `campaign.json`. Only one invocation can use a state file at a time.

For each tuned workload and resolution:

- Keep all reconnaissance and confirmation suites and run manifests, including
  rejected candidates and the stderr proving a CUDA memory limit.
- Keep `disqualifications.json` if a winner was replaced, and the failed
  parity reports it references. Resume verifies these before the first skip.
- Keep the TAS preflight MP4s, including shared controls, until winner quality
  is recorded as complete for that resolution. They are not needed to resume
  a later campaign or to export the results.

Keep the files referenced by quality reports, including run manifests,
metric logs, statistics and crops. Archive `trtexec.stdout.log`,
`trtexec.stderr.log` and `trtexec.times.json` with each diagnostic run so
the exporter can cross-check measured queries, throughput and process time.
Do not fill in missing measurements from the requested iteration count.
Keep the Nsight `.nsys-rep` and its
standalone `.sqlite` together. Resume checks both against the hashes recorded
at capture time. Restoring the original files is sufficient if the journal
and hashes match. Do not backfill missing hashes on an old trace: collect
fresh diagnostics if a new verified export is needed. This does not require
rerunning a completed product campaign or retaining disposable MP4s.
If an output is missing or changed, restore the original or archive the
attempt and start fresh. Do not edit the journal to skip a step. Older state
files without these records cannot be resumed.

For an unrecorded smoke, project measurement, trtexec or Nsight diagnostic,
resume archives the nonempty output directory under its sibling `.retries/`
and repeats the step. An unrecorded comparative quality step repeats both gates:
the tensor and product-output directories are archived separately, even if one
already contains a report. A comparative campaign that has not started yet
starts normally; existing campaigns still require their matching config and
journal. The workflow never archives an entire campaign to bypass these checks.

Tuned winner quality is resumed at the tensor or product stage. A successful stage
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
reports a partial output directory, move only the named attempt aside and
resume; retain it with the other evidence.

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

- each suite contributing measurements is `valid`; individual suites can be
  acceptance-only (`publishable: false`);
- the final campaign is `valid` and `publishable: true`; for a tuned claim,
  require the same of the two-resolution publication matrix, not its
  single-resolution wrappers;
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

Use the same operations as the workflow to reproduce one failed step:

```bash
python3.12 -m benchmarks step --help
python3.12 -m benchmarks step verify --workload span
python3.12 -m benchmarks step run-trtvideo --workload span --variant 1080p
python3.12 -m benchmarks step profile-nsight --workload span --variant 1080p
```

Individual steps do not update the high-level workflow journal. Prefer
`python3.12 -m benchmarks <goal>` or `benchmarks/bin/run-benchmark.sh <goal>` for a full run.
