# Changes

This versioned changelog records notable user-facing and operational changes. It
is not a replacement for `git log` and does not list every patch or refactor.

Measured performance changes and benchmark comparisons are recorded separately
in `docs/PERFORMANCE_LOG.md`.

## Maintenance Rules

Add notable new changes to `Unreleased`, grouped by purpose:

```text
## Unreleased

### Added
### Changed
### Fixed
### Removed
```

List released versions in reverse chronological order.

`Unreleased` describes the net change from the latest released version, not
the implementation history within the release cycle. Fold intermediate fixes
and renames into the final feature description. Omit features that were both
introduced and removed before release; `git log` retains that history.

Include the following in `CHANGES.md`:

- CLI, Docker workflow, engine metadata, and runtime-default changes;
- output, encoding, color metadata, benchmark, or manifest behavior changes;
- project-structure migrations that affect agents or developers;
- breaking changes and manual migration steps.

Do not include:

- small refactor-only changes without behavioral impact;
- extraction of magic numbers into constants;
- typo or documentation cleanup that does not affect workflow;
- local runbook clarifications that do not change an interface or runtime
  behavior.

## Versioning

The version in `pyproject.toml` is increased for a release, not for every commit.

Before `1.0.0`, use pragmatic semantic versioning:

- increment `PATCH` within the current `0.MINOR` line (for example,
  `0.7.0` to `0.7.1`) for bug fixes, runbook/documentation fixes, and
  compatible operational changes;
- `0.MINOR.0` - a new feature, new CLI/workflow, or changed default behavior;
- `1.0.0` - when the CLI and Docker/runtime workflow are considered stable.

## Unreleased

## 0.8.0 - 2026-12-25

### Added

- Added `trtvideo --cuda-wait blocking` to reduce CPU use during GPU waits
  at a possible throughput cost. On fused SDR it also waits on the processing
  stream before each frame. The default (`auto`) leaves CUDA scheduling unchanged.
  Completion JSON records the requested policy in `request.cuda_wait`.
- Added an opt-in [within-host SDR A/B check](TESTING.md#within-host-sdr-ab)
  with a versioned protocol and per-process NVML, backend and output evidence.
  It checks the destination and native packages up front, requires continuous
  process memory readings and compares unrounded paired timings. The protocol
  omits GPU UUIDs and the loaded module path is relative to the checkout.
- Added `--opt-level` and `--workspace-gib` to `build-engine`; the defaults
  remain 5 and 8 GiB. New engine manifests record both settings and timing
  caches are not reused across different settings.
- Exposed the existing model tools and compatibility input preparer as
  `trtvideo export-onnx`, `trtvideo prepare-onnx`, `trtvideo build-engine`, and
  `trtvideo prepare-compatibility-input`. Their standalone commands still work
  in the corresponding images. Export and ONNX preparation require model-tools
  in Docker. Export and build support `--quiet` without hiding errors. ONNX tools accept
  `--model-path` (export) and `--output-dir` (export and prepare) as well as
  the original underscore spellings.
- Added two explicit policies for progressive HEVC Main10 PQ/HLG inputs:
  `--hdr-mode preserve` requires a hash-bound HDR model declaration and produces
  Main10 with verified color and static HDR signalling, writing mastering-only
  metadata without a second video-track rewrite; `--hdr-mode tonemap`
  converts to 100-nit SDR BT.709 before inference with an SDR model. Compatibility
  reports accept declared SDR-capable engines but do not validate HDR domains.
  The runtime checks the declared hash against the exact engine bytes it loads.
  HDR kernels use the newest compatible NVRTC PTX target.
  The final container probe verifies HDR color. `trtvideo doctor --hdr [preserve|tonemap]`
  checks the driver bindings, NVRTC, Main10 decode and the selected mode's
  encoder on the requested GPU without making them SDR requirements.
- Added native Linux x86_64 processing and demo installs with the `gpu` and
  `demo` Python extras. The environment doctor works without Docker and checks
  FFmpeg's required encoder and pixel format, ffprobe and a CV-CUDA allocation
  on the selected GPU. On this platform `export` and `demo` require CPU PyTorch;
  image-only dependencies are private groups, not installable extras.
  Docker remains the benchmark and compatibility reference.
- `trtvideo --version` prints the installed package version without initializing
  the GPU. Running `export-onnx` without export dependencies now explains which
  extra or Docker image to use before creating any output.
- Stable GitHub releases publish the GPU-tested wheel and source distribution
  to PyPI through Trusted Publishing. The `trtvideo-release.txt` attachment
  lists the verified commit, both image digests and, for stable releases,
  checksums for the wheel, sdist and two optional native dependency lists.
  Use the [constraints files](TESTING.md#restore-a-tested-native-environment)
  to reinstall the versions tested with `gpu` or `demo`. Prereleases publish
  images only.
- Added `trtvideo demo` to the model-tools image: run the sample upscale from
  a mounted directory without cloning the repository or preparing an engine.
  `make demo` calls the same command from a checkout. Interrupted downloads
  discard their temporary files and leave previously cached assets untouched.
  Demo checks dependencies before downloading and rebuilds damaged or stale
  FP16 graphs from the verified FP32 export before replacing the cached pair.
  Cached engines must match the GPU and runtime; unrelated processing errors
  do not trigger an engine rebuild. A failed validation preserves the last
  successful video and report together. A separate monthly check verifies
  the two upstream downloads without adding a network dependency to PR tests.
- Docker and CI require both mypy and ty for application and benchmark code.
  `make typecheck` also tests valid and invalid native API calls, including
  fused SDR, HDR, NVRTC and TensorRT. Run either checker separately with
  `make typecheck-mypy` or `make typecheck-ty`.
- Dependabot proposes monthly updates for GitHub Actions and the four dev
  check tools. GPU runtime and model export upgrades remain manually qualified.
- Added an opt-in full-dependency type audit (`make build-typecheck-runtime`
  and `make typecheck-runtime`) that checks local declarations against the
  installed CUDA driver, runtime and NVRTC Python bindings without a GPU.
  CI also tests ONNX export with CPU PyTorch (`make test-export-integration`).

### Changed

- Frame and profile timing summaries use bounded storage even on long videos.
  Their JSON fields and short-clip warmup behavior are unchanged.
- Compatibility reports distinguish manual evidence from a matching
  `compatibility-check` journal and report journal errors separately from
  video validation. They reject known floating image references and
  input/output aliases, and flag identical video hashes or differences
  between the smoke and reporting environments for review. A new
  `--output-dir` may include missing parent directories.
- `prepare-onnx` and `compatibility-check` preserve fixed axes and equality
  between repeated dimensions within each tensor. They use square defaults
  for square models. Pass `--scale N` when shapes and metadata do not establish
  the scale; preparation no longer assumes 2x. Shape inference now catches
  conflicts in computed sizes such as `Shape` feeding `Resize` or `Reshape`
  before replacing a graph and its receipt. Existing variants are protected
  against conflicting scales. Mixed FP16 preparation preserves the original
  input and output types independently. TensorRT checks the prepared dimensions
  at build time.
- Demo, compatibility and benchmark checks use the reported base frame rate
  if the average rate is unavailable, including FFmpeg's `0/0`. Video timing
  still follows the presentation timestamps.
- Video output is restricted to single-file MP4, M4V, MOV and MKV containers.
  FFmpeg preflight uses a private directory and the same explicit muxer as
  the final output, so segmented formats cannot overwrite neighboring files.
- H.264 and HEVC inputs with changing sequence parameters are rejected before
  threaded decoding, including for `--max-frames`. SDR and HDR reject unexpected
  NV12 and P016 geometry instead of guessing the UV plane offset.
- SDR output now signals centered chroma to match the existing 2×2 averaging
  filter. SDR input accepts left, center or unspecified chroma positions.
  The staged output must match the requested codec, pixel format and color tags.
- Limited-range BT.709 SDR with dense FP32 model inputs and outputs now uses
  fused GPU color conversion when NVRTC supports the device. Other SDR modes
  continue to use CV-CUDA. No new dependency or command-line flag is required.
- Benchmark workflows run through `python3.12 -m benchmarks` from the checkout.
  Replace low-level `make -C benchmarks` recipes with `python3.12 -m benchmarks step --help`;
  the existing workflow launcher and root figure targets remain available.
  GPU-free plans work before asset preparation and print JSON on stdout.
  Resume verifies completed outputs, candidate runs and exclusions, required
  preflight videos, Nsight trace and database hashes, and image IDs under a single-writer lock
  and archives unfinished project, diagnostic and comparative quality attempts.
  Start a fresh workflow for older journals without output hashes.
- Benchmark output validation and lifecycle analysis now live in the repository
  harness, not the Python distributions. The harness counts frames in its full
  decode instead of decoding each output twice. The processing CLI emits the
  selected SDR backend, NVRTC version and fallback reason for measured
  runs. The tensor reference and campaign must agree on this conversion.
- Benchmark GPU containers now expose only the selected host GPU. Repeated
  video runs check every decoded luma frame within the same configuration.
  Campaigns keep measured MP4s for comparison with the retained quality run
  and discard successful warmup videos. Differences
  block publication and trigger per-frame and full-clip metrics when the
  original files are available. Start new runs rather than reusing older
  manifests without conversion or luma evidence.
- Full-range SDR processing accepts FFmpeg's `yuvj420p` format without a
  preliminary transcode and omits the two GPU buffers needed only for
  limited-range conversion.
- Plain video-only H.264 MP4 jobs check the output muxer without a synthetic
  encode. Final output verification and the full preflight for complex media
  are unchanged.
- Rebuilding production, model-tools and benchmark images after a source edit
  reuses the locked dependency layers. Changing only revision or build date
  updates the image metadata without reinstalling the project. CI and release
  builds reject an outdated `uv.lock` before using frozen dependencies.
- Docker development checks run as the invoking user rather than leaving
  root-owned caches and bytecode in the checkout.
- `make check-benchmark-abi` and its manual GPU workflow verify the current
  lock on the pinned benchmark TensorRT base with full- and limited-range H.264 round trips.
- `make check-dockerfiles` runs the same static checks as CI for the
  production, development and benchmark Dockerfiles without building GPU images.
- Engine builds stop with an explicit error if TensorRT cannot create required
  objects or rejects the requested timing cache or optimization profile, rather
  than continuing with incomplete build settings.
- Host benchmark entrypoints resolve pure-Python helpers from the checkout's
  `src/` directory without requiring a host installation of `trtvideo`.
- Product-output quality checks decode each MP4 pair once for PSNR and SSIM,
  reject short comparisons without padding, and retain separate per-frame
  statistics even when the evidence directory contains FFmpeg filter characters.
- TAS preflight reuses verified trtvideo and vs-mlrt controls across its four
  I/O profiles. The selected pair still runs an independent full quality gate.
  The parent verifies adapter and FFmpeg hashes outside process timing.
  Rebuild TAS images and engines before starting a new campaign. An incomplete
  MP4 no longer masks an independently verified CUDA out-of-memory failure.
- Benchmark GPU utilization excludes exact start and exit readings. NVML
  reports board limits, reliability and unknown clock bits without changing
  which slowdown reasons invalidate a measurement.
- Tuned publication binds selection, search state, TAS preflight, quality
  reports and run manifests to the campaign. Matrix verification and export
  recheck winner quality against the workload. Export replays candidate
  selection, TAS execution profiles and exclusions, and round order. It
  checks process timing, video cadence, GPU telemetry, CPU and energy
  accounting before computing statistics. Inference exclusions require
  matching input digests for every frame and output metrics consistent with
  the capture digests. Both tensor and MP4 exclusions must be reproducible
  from the recorded scores and workload thresholds. Shared failures cannot
  disqualify an individual winner.
  Video cadence checks include the final GOP. Diagnostic export checks the
  `trtexec` command and timing against retained logs. Resume and export
  require a 120-frame Nsight capture with matching cadence before computing
  per-frame metrics. Existing published snapshots remain readable,
  but incomplete raw evidence cannot be republished.
- Benchmark preparation verifies each cached FP16 model against its FP32
  export, conversion settings and tool versions. Rerun asset preparation once
  for older caches; an unchanged verified resolution is not reconverted.
- Video processing preserves source frame timestamps and audio sync on VFR
  inputs, including finite files without a declared frame count or duration
  and runs limited by `--max-frames`. H.264 Matroska retries a skipped first
  GOP before inference. MP4 edit-list preroll does not count towards displayed
  frames. Stream-copy cuts of H.264 and HEVC MP4 files with B-frames no longer
  fail at EOF when the edit list leaves a sub-frame remainder in the header.
  Final remux requires temporary disk space
  for one additional compressed video track beside the output. If processing
  fails, the temporary track is closed without a trailer error masking the
  original failure or replacing an existing output. A limited run rejects
  copied subtitle cues that outlast the clip or lack a verifiable end.
  MP4/MOV edit lists account for audio sample clocks. Global title and
  comment are checked before publication; other global tags are best effort.
- Atomically published videos respect normal file creation permissions and
  retain the permission bits of an existing regular output on replacement.
  The processing CLI cleans up on `SIGTERM` and reports native codec failures
  and CUDA device selection errors with their context instead of a traceback.
- Stage profiling reuses five CUDA events instead of retaining five per frame.
  The profile table and JSON report keep their existing timing and warmup rules.
- Video processing and user-supplied compatibility inputs preserve quarter-turn
  display rotation and non-square pixels without changing engine dimensions.
  Unsupported display transforms are rejected before inference.
- Replacement video tracks retain source language, names and descriptive
  dispositions. Containers that would silently discard these properties
  are rejected before inference.
- CLI smoke checks print compact success lines instead of full help text;
  failed commands retain their captured output and stop the check.
- `make test` and the test stage of `make check` show GPU-free test progress
  by file and report one total duration for the pytest session. The lightweight
  gate also tests ONNX precision detection and lints shell scripts with ShellCheck.
  CI runs the media tests on both FFmpeg 5.1 and 6.1.
- Both release runners check the live Git tag against the event commit on
  every attempt, including retries. GHCR promotion rechecks it after GPU
  acceptance. Missing or moved tags and ambiguous registry lookups stop the
  release. Fork package names are lowercased. A read-only report identifies
  old candidate-only versions for manual review.
- GHCR tags are assigned only after both candidate digests pass packaging
  and GPU checks and have separate FFmpeg, x264 and x265 package records.
  Both images must retain the NVIDIA license; model-tools and the native
  demo installation must use CPU-only PyTorch and torchvision.
  `make test-release-gpu` covers both HDR doctor modes and static ONNX with
  external weights in production, plus static and dynamic ONNX in model-tools.
  Production and the native wheel must produce the same decoded frames and
  timestamps under `auto` and `blocking` within each environment.
  PR checks rehearse promotion and retry against a disposable local registry.
- Updated production and model-tools to digest-pinned TensorRT `26.11-py3`
  (TensorRT 11.5, CUDA 13.5), CV-CUDA 0.19 with true FP16 I/O, and
  PyNvVideoCodec 2.2.4. Model-tools uses CPU-only PyTorch 2.15. **Upgrading
  from v0.7.0:** rebuild engines from ONNX with a fresh timing cache, run
  `trtvideo doctor` and try `--max-frames 30` before a full video. Keep separate
  caches for Docker and native installs: their TensorRT builds differ.
  The controlled benchmark
  keeps a separate `26.08-py3` pin (TensorRT `11.2.1.2`); its measurements
  do not describe the upgraded production image.
- Replaced VSGAN-tensorrt-docker with pinned TheAnimeScripter in the active
  comparative and tuned benchmark matrix. TAS has a separate engine/runtime
  and a quality-gated CPU/NVDEC x FFmpeg/neLux search; vs-mlrt retains its
  stream search. Use the `build-tas`, `build-tas-engine` and `run-tas` steps
  with `--tas-engine`, `--decode-method` and `--writer` for overrides. Old workflow
  states cannot resume the new participant contract. The TAS adapter fixes
  static-engine shape binding, uses image-locked initialization, and normalizes
  NVENC settings without changing native per-frame operations. Cached quality
  preflight is bound to the shared CPU/GPU session contract and checked against
  live hardware before starting or resuming a sweep.
- Published fresh September RTX 3090 and RTX 4090 tuned campaigns and
  diagnostics for trtvideo, vs-mlrt, and TAS on TensorRT 11.2.1.2. Updated
  tables, conclusions, and light/dark figures, including TAS I/O categories,
  per-configuration CPU/VRAM charts kept separate by search stage,
  retry history, and the retained RTX 4090 stability outlier. Earlier VSGAN
  results remain in Git history. Export rechecks artifact hashes, quality
  roles, TAS preflight profiles, shared hardware, and recorded runtime metadata
  before publication. Candidate resource medians are recomputed from the same
  raw runs as FPS, with explicit baseline-relative VRAM accounting and hashed
  suite/run provenance. Published tuned JSON identifies the search contract
  for each workload; the reported measurements are unchanged. Both figure
  targets now verify the tuned and diagnostic snapshots against their
  publication indexes before rendering.

### Fixed

- After device selection, `trtvideo doctor` reports GPU identity, CUDA versions,
  and VRAM independently instead of marking all three as failed on one bad query.
- Model preparation and engine build diagnostics now go to stderr rather than
  stdout, including native ONNX parse failures and profile guidance.
- Model manifests reject non-integer tensor dimensions, and media validation no
  longer treats fractional or boolean packet timestamps as integer ticks.
- `build-engine` now explains before compiling a dynamic profile that video processing requires a static engine. Dynamic profiles remain available for other TensorRT consumers.
- Benchmark aggregation rechecks process timing, media, NVML and quality
  evidence instead of trusting reported status and FPS. New measurements
  require complete NVML coverage with no gap over five sampling intervals.
  Warmup OOM classification now requires independent telemetry and excludes
  timeouts and unrelated validation failures. New `trtexec` diagnostics bind
  each engine to the workload ONNX and retain the metadata for publication.
  Previously published snapshots are unchanged.
- Direct `trtexec` retries refuse nonempty output directories. Diagnostic
  publication checks the measured workload contracts (`--contract-root`),
  run count and QPS statistics against the raw runs. Workflow resume verifies
  the files referenced by comparative and tuned campaigns before skipping them.
- Tuned confirmation excludes a candidate with verified excessive spread
  without aborting healthy alternatives. A proven OOM in the CUDA Graph
  probe or before the first in-process NVML sample is retained without an FPS
  point; the latter requires clean boundary samples and can leave an incomplete
  MP4. Invalid media alone never proves OOM. Resume preserves unrecorded
  smoke attempts and reuses verified winner-quality stages.
- Ignore embedded cover art when selecting the source video for inference,
  compatibility input preparation, packet counts and full-decode checks.
  Compatibility reports accept full-range SDR H.264 with matching range tags.
- Processing rejects multiple non-cover video tracks and explicitly interlaced
  SDR before GPU initialization. VFR encoding uses the average frame rate
  for rate control and keyframe spacing instead of the timestamp grid.
- Verify unexpected decoder starts and early EOF against source packets
  before replacing an output. A longer audio track no longer stretches
  the last video frame when FFprobe infers a Matroska stream duration.
- `export-onnx` protects the checkpoint and publishes all requested sizes with
  their evidence only after every export succeeds. Both `export-onnx` and
  `prepare-onnx` stage graphs, external weights and reports privately and
  roll back replacements on publication errors. `prepare-onnx` refuses to
  replace a prepared variant with another scale at the same path. Use a
  different `--output-dir` for the new scale.
  Concurrent demos must use separate cache roots.
- Fixed duplicate cast outputs when multiple unnamed ONNX nodes consume
  the same input during FP16 conversion. Managed FP16 caches from the
  previous conversion policy are regenerated on demand.
- Publish model sidecars and process result/profile files without shared
  temporary names. Compatibility reports reject destinations that overlap
  their inputs, including external weights of incomplete ONNX bundles and
  checkpoint exports. If input paths cannot be determined, use a fresh
  report directory. Publication errors roll back both JSON and Markdown.
- Reject overlapping processing destinations, including hard links. Progress
  and lifecycle reports no longer truncate linked files. Native SDK warnings
  go to stderr instead of corrupting JSON or JSONL on stdout. Invalid explicit
  bitrates are rejected before GPU initialization. Automatic targets that do
  not fit the two-second NVENC buffer are rejected before opening the codecs.
- Container detection no longer bypasses the supported-platform check in `trtvideo doctor`.
- Engine builds honor the same visible GPU index as processing and verify the
  GPU and runtime before reusing a builder timing cache.
- Keeping a pipeline object after processing no longer keeps its input file,
  codec sessions or TensorRT runtime alive, including when profiling is enabled.
  The source decoder and encoder are released before HDR output light measurement or remux.
- Reject explicitly unsupported SDR matrices and unsignallable color tags
  before inference instead of processing with or reporting the wrong matrix.
- Invalid engines and missing execution contexts raise catchable exceptions
  instead of exiting an embedding Python process. The CLI still exits with
  status 1 for these errors.
- Prevented silent inference corruption when CV-CUDA padded rows beyond the
  stride expected by TensorRT (for example, 854-pixel FP32 input). Linear
  engine bindings now use packed rows and are checked before processing.
- Failed `build-engine` rebuilds no longer overwrite a working engine, timing
  cache or manifest. A requested cache must be successfully serialized.
- `build-engine` rejects networks without exactly one input and one output
  before compilation instead of publishing an engine the video pipeline cannot use.
- Compatibility resume verifies external ONNX weights and the physical GPU
  used for the run. Older journals require a new output directory.
- `compatibility-check` reads the scale written by `export-onnx`. Dynamic
  models carrying this metadata no longer need a redundant `--scale`, and
  conflicting scale declarations are rejected before engine building.
- Compatibility input preparation rejects overlapping paths and preserves the
  previous video and manifest on failure.
- Compatibility checks no longer fail at the reporting step merely because the
  model or workspace is in a home directory. Generated public commands use
  portable paths; execution and resume still use the original paths.
- Compatibility reports now reject negative export errors (including RMSE),
  matching the checks already applied to cached exports.
- Benchmarks require a pre-start GPU baseline and in-process power evidence,
  reject unavailable throttle telemetry, and time-weight GPU utilization.
  Corrected frame-progress and tied lifecycle markers without changing the FPS
  timer. Rotated campaigns measure idle waits with a monotonic clock, including
  on resume; older event logs remain readable. A configurable per-process
  deadline prevents stalled runs from blocking a campaign indefinitely.
- Diagnostic publication checks archive paths before opening evidence, requires
  explicit passing output checks and a standalone Nsight SQLite export, and
  hashes large trace files in chunks. Benchmark numeric parameters and JSON
  reports reject non-finite numbers.
  Previously published results do not need to be regenerated.
- Stage profiles report an unavailable allocator peak as JSON `null`, not zero.
- Fixed manual compatibility reports accepting an unrelated engine with the
  same tensor shapes. Reports now verify direct and prepared ONNX builds
  against the claimed model or its specific checkpoint export.

## 0.7.0 - 2026-09-03

### Added

- Added the resumable `trtvideo compatibility-check` model-tools workflow. One
  command now prepares a pinned live-action input, exports or prepares ONNX,
  builds a GPU-specific engine, runs and validates a 120-frame smoke test, and
  writes issue-ready evidence. It supports checkpoints, static/dynamic ONNX,
  custom input, `--dry-run`, `--resume`, step progress, and elapsed heartbeats.
  Static ONNX checks also run in the narrower production image; checkpoint and
  dynamic-ONNX paths fail early there with model-tools guidance. The documented
  Docker working-directory contract keeps emitted artifact paths valid on the
  host after the container exits.
- Release automation now publishes a separately approved
  `trtvideo-model-tools` GHCR image with immutable tags, SBOM, provenance,
  signed attestation, digest asset, and unauthenticated-pull smoke coverage.
- Added CodeQL analysis for pull requests, `main`, manual runs, and a weekly
  scheduled scan.

## 0.6.0 - 2026-09-02

### Added

- Added `trtvideo compatibility-report` to verify and combine source identity,
  export conformance, static engine metadata, runtime readiness, exact commands,
  and complete smoke-output media checks into sanitized JSON and issue-ready
  Markdown.
- Added versioned production process reporting: `--result-json` writes one
  completion document and `--progress-jsonl` writes interval progress events,
  with `-` available as an exclusive machine-readable `stdout` destination.

### Changed

- Benchmark summary figures now show normalized end-to-end throughput with
  absolute FPS labels alongside linear CPU and peak VRAM comparisons.
- Documented where DeepStream, Video2X, chaiNNer, NVIDIA-accelerated FFmpeg, and
  VapourSynth fit relative to the project's deliberately narrow runtime scope;
  corrected the current reason Video2X remains outside the benchmark matrix.
- Defined maintainer-owned triage for model compatibility reports: reporters
  submit one issue with attachable generated evidence, accepted reports receive
  `community-reported`, and the maintainer owns the matrix pull request.
- Human process logs now use `stderr`; progress reports percentage, wall-window
  FPS, and frame-loop ETA, while the final summary separates frame-loop, active-
  pipeline, and in-process wall throughput. `--quiet` suppresses human progress
  and summary output without disabling requested machine reports.

## 0.5.0 - 2026-08-19

### Added

- Added a model compatibility matrix, a documented tensor/export contract, and
  a structured community compatibility report for models outside the published
  benchmark set.
- Published a separate privacy-reviewed RTX 4090 tuned and diagnostic snapshot.
  Benchmark figure generation and validation now discover every published
  hardware directory instead of checking only the RTX 3090 result.
- Added cached source-model export conformance before engine builds. A
  deterministic FP32 probe now compares the original PyTorch checkpoint with
  ONNX Runtime CPU under strict numerical thresholds; benchmark asset
  locks bind the evidence to checkpoint, toolchain, exporter contract, and
  generated FP32 ONNX hashes without adding work to timed campaigns.
- Added `trtvideo doctor`, a fast static environment readiness check for
  Docker execution, the NVIDIA driver and selected GPU, CUDA, TensorRT,
  CV-CUDA, NVDEC/NVENC, PyNvVideoCodec, VRAM, and writable disk capacity.

### Changed

- Added a bounded cross-GPU SPAN scaling analysis to the published RTX 4090
  result. The performance log now keeps current-runtime measurements in detail
  and condenses superseded legacy experiments into a retired summary.
- Replaced the synthetic one-second demo video with a pinned five-second
  CC BY-SA 4.0 beach excerpt with audible surf. The demo verifies and records
  provenance, attribution, modifications, source audio, and relative chroma;
  browser-friendly MP4 replaces the former rich MKV fixture, whose synthetic
  coverage remains isolated in integration tests. Prepared input caches are now
  bound to the source hash and complete FFmpeg command. High-bitrate AAC and
  a source-relative integration-test gate prevent audible degradation during
  preparation without adding comparative analysis to the demo runtime.
- Documented the short-lived topic-branch policy; merged pull-request branches
  are deleted automatically by the repository.
- Generalized `export-onnx` from a hard-coded 2x contract to a scale inferred
  from the source model. Versioned ONNX metadata and export-conformance evidence
  now bind the inferred scale and reject full-size exports that change it.

### Fixed

- Made resumed tuned workflows start untouched winner campaigns normally while
  retaining strict resume checks for campaigns that already have immutable
  evidence. Benchmark environment manifests now query the CUDA runtime directly
  through CUDA bindings instead of relying on `torch.version.cuda`, which is
  unavailable with the CPU-only model-export toolchain.
- Preserved PyTorch channel ordering when exporting x2 RRDB models that use
  `pixel_unshuffle`. The ONNX exporter previously emitted an incompatible
  `SpaceToDepth` operation, which mixed RGB channels and desaturated
  RealESRGAN_x2plus output. Versioned export metadata now invalidates affected
  cached demo models and engines automatically, benchmark asset verification
  rejects legacy graphs, and demo validation now checks that the deterministic
  color fixture retains a broad chroma range.
- Removed the implicit Python 3.11 requirement from release validation and
  Docker image builds. The release workflow uses POSIX `awk`, while Makefiles
  read the controlled project version with POSIX `sed`, preserving the
  benchmark orchestrator's Python 3.10 contract and failing before a build if
  the version is unavailable.

## 0.4.0 - 2026-08-14

### Added

- Licensed the project source and documentation under Apache License 2.0;
  added a redistribution inventory and third-party notices for dependencies,
  models, and media. A release-only GHCR workflow publishes the production
  target with a pinned base, SBOM, provenance, signed attestation, OCI metadata,
  and an immutable digest attached to the GitHub release.
- Added a self-contained `make demo` GPU workflow with pinned
  RealESRGAN_x2plus weights, generated rich-media input, engine compilation,
  full output validation, and reusable verified intermediates. Model export
  also supports explicit `--size` and `--name` values.
- Added a media-preservation contract that stream-copies supported audio,
  subtitle, data, attachment, chapter, and metadata content. A preflight rejects
  incompatible output containers before inference, and successful processing
  publishes the result atomically.
- Added GitHub Actions checks for Ruff, mypy, compileall, unit and media
  integration tests, CLI smoke tests, benchmark-figure drift, and static
  Dockerfile validation without downloading the TensorRT production base for
  regular CI.
- Added contribution and security policies, structured bug and feature issue
  forms, and complete package discovery metadata for the public repository.
- Added one goal-based benchmark interface for project regression, comparative,
  adaptive tuned, and diagnostic workflows, with reproducible RealESRGAN_x2plus
  and SPAN x2 workloads, pinned external environments, verified assets,
  GPU-specific engines, smoke checks, and revision-bound resume state.
- Added externally timed rotated campaigns with process-attributed CPU use,
  NVML power/utilization/VRAM sampling, lifecycle scopes, sanitized environment
  data, content hashes, output validation, and machine-checked workload
  contract versions.
- Added shared-input TensorRT parity, production-preprocessing diagnostics, and
  full decoded-product PSNR/SSIM evidence. Comparative results are publishable
  only when performance and quality evidence share the same assets, engines,
  images, contracts, clean repository revision, and recorded hardware, driver,
  and power-limit environment. Capture evidence fails closed on suspected
  cross-implementation output reuse.
- Added upstream-default and adaptive best-tuned comparison profiles. Tuned
  selection uses short reconnaissance, full confirmation for the strongest
  candidates, explicit resource-limit evidence, and winner-only quality gates.
- Added reproducible Nsight Systems/NVTX diagnostics and generated light/dark
  benchmark figures. Privacy-reviewed RTX 3090 evidence and validated compact
  tuned/diagnostic JSON exporters are published under `benchmarks/results/`.

### Changed

- Renamed the project, Python distribution, import package, Docker images,
  production command, and benchmark implementation to `trtvideo`. Sources now
  use the standard `src/trtvideo/` layout, the CLI defaults to the
  `_processed` suffix, and no pre-release compatibility aliases are retained.
- The production runtime now has one GPU-resident contract:
  NVDEC -> CV-CUDA -> TensorRT -> CV-CUDA -> NVENC. Runtime inference uses
  CV-CUDA-owned buffers and direct TensorRT bindings without importing PyTorch;
  PyTorch remains limited to model export.
- Split local model export and ONNX conversion into the non-published
  `model-tools` image. The production image now contains only processing and
  engine-build commands; model-tools use CPU-only PyTorch, and benchmark builds
  inherit that toolchain without requiring a separate production build.
- NVENC packets now stream into one long-lived FFmpeg mux process instead of a
  temporary elementary-stream file. MP4 `faststart`, stream preservation,
  shortened-output duration, and atomic publication are part of the same output
  contract.
- Replaced the single-subclass pipeline hierarchy with one explicit
  `NvcodecPipeline` orchestrator and typed `ProcessConfig`, with separate media,
  NVCodec, muxing, profiling, and benchmark instrumentation boundaries.
- Moved benchmark orchestration, CPU/NVML sampling, environment collection, and
  suite policy out of the production package and into the optional benchmark
  image. Benchmark Make targets live under `benchmarks/`; the root Makefile
  contains project build and quality checks.
- Comparative campaigns use explicit `execution_profile` terminology,
  immutable settings, rotated order, adaptive stability checks, and
  machine-readable scheduling evidence. Stage profiling remains diagnostic and
  is never reported as end-to-end throughput.
- The canonical benchmark input is a 70-second CC0 live-action Madrid source.
  Preparation records deterministic frame dropping by timestamp to 24 fps and
  ordinary x264 input B-frames, while the independent NVENC output contract
  remains B-frame-free.

### Fixed

- Corrected limited-range NV12 handling: video-range Y/UV values are expanded
  before RGB inference and compressed again before NVENC, while full-range input
  remains unchanged. Production and the trtvideo tensor reference capture share
  this exact CV-CUDA frame path.
- Kept NVDEC batches alive until their CUDA work completes and placed CV-CUDA,
  TensorRT, and NVENC on the intended stream, preventing asynchronous surface
  reuse. `--max-frames` also stops without fetching an unnecessary decoder
  batch before encoder flush.

### Removed

- Removed the CPU-frame/PyTorch runtime backend and the `--backend`, `--crf`,
  and product `--cuda-graph` options. Production video processing now exposes
  only the GPU-resident NVCodec contract.
- Removed `docker-compose.yml` and its duplicate fixed-path examples. The
  supported quick start is `make demo`; normal processing uses the explicit
  Docker commands in `README.md`.

## 0.3.1 - 2026-07-20

### Changed

- The non-profile `nvcodec` path now passes the runtime CUDA stream to NVENC and
  no longer synchronizes the host thread before every `Encode`, reducing CPU
  busy-wait without changing the CLI.
- Moved inference, TensorRT runtime, and backend documentation from agent
  instructions to public `docs/ARCHITECTURE.md`. `AGENTS.md` now contains only
  agent working rules and links to canonical documentation.

## 0.3.0 - 2026-07-12

### Changed

- Updated the base Docker image to `nvcr.io/nvidia/tensorrt:26.06-py3`.
- Migrated the TensorRT build workflow to TensorRT 11 strong typing. FP16 is now
  selected through `prepare-onnx --precision fp16`, and `build-engine` compiles
  the already typed ONNX without precision builder flags.
- Added `onnxconverter-common` to runtime/export dependencies for lightweight
  mixed-precision ONNX graph rewriting.

### Fixed

- The `nvcodec` backend now sets `gop` and `idrperiod` explicitly to
  approximately one keyframe per second, preventing one IDR/keyframe for the
  entire output.
- `prepare-onnx --precision fp16` no longer runs a ModelOpt/ONNX Runtime
  reference pass on a full frame and no longer requires more than 15 GB of
  memory for 1080p conversion.

### Removed

- Removed the runtime model registry and automatic engine discovery. `upscale`
  and `benchmark-upscale` now require explicit `--engine`; `--registry` was
  removed from `build-engine`. The `<engine>.json` sidecar remains metadata for
  one specific engine.
- Removed the obsolete `RUNBOOK_REALESRGAN_SPAN.md`.
- Removed the obsolete archived plan `docs/archive/TASKS.md`.
- Removed weak-typing `--fp16`, `--no-fp16`, and experimental `--fp16-io` flags
  from `build-engine`. Use an FP16 ONNX with TensorRT 11.

## 0.2.0 - 2026-05-31

### Added

- Added a `Makefile` with Docker-only `build-dev`, `check`, `test-unit`, `lint`,
  `typecheck`, and `compile` commands.
- Added a Docker-only pytest unit-test architecture for pure-Python contracts.
- The `nvcodec` backend now estimates target bitrate from source video bitrate
  by default.
- Automatic bitrate formula:
  `source_bitrate * (pixel_ratio * fps_ratio) ** 0.6`.

### Changed

- `--bitrate-mbps` remains an explicit override for reproducible runs.
- `--crf` is no longer supported by `nvcodec`. The backend uses automatic
  bitrate from source metadata or explicit `--bitrate-mbps`. If source bitrate
  is unavailable, `--bitrate-mbps` must be provided.

### Fixed

- The `nvcodec` backend disables B-frames in NVENC (`bf=0`) to avoid reordered
  timestamps and `non monotonically increasing dts` errors during FFmpeg MP4
  validation.
- The `nvcodec` backend no longer rounds fractional FPS to an integer before
  passing it to the PyNvVideoCodec encoder. Mux still uses the exact
  `ffprobe r_frame_rate`.

## 0.1.0 - 2026-05-27

### Changed

- Renamed the project to `ai-media-enhancer` and the Python package to
  `ai_media`.
- Selected a root package layout without an additional `src/` layer.
- Renamed the Docker virtual environment to `/opt/ai-media-enhancer`.
- Updated Docker image examples to `ai-media-enhancer:latest`.

### Docs

- Replaced `CLAUDE.md` with `AGENTS.md`.
- Moved `OPTIMIZATIONS.md` to `docs/PERFORMANCE_LOG.md`.
- Moved `TASKS.md` to `docs/archive/TASKS.md`.
- Added `docs/ROADMAP.md` as the concise current plan.
- Removed the obsolete `scripts/run_batch.sh`.
