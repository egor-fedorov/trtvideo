# Benchmark Methodology

## Purpose

The benchmark tests whether the GPU-resident
`NVDEC -> SDR conversion -> TensorRT -> SDR conversion -> NVENC` pipeline retains an advantage
across the complete path from compressed input to a valid MP4 output.

The active matrix is trtvideo, vs-mlrt (`vstrt`), and TheAnimeScripter (`tas`).
vs-mlrt is the shared-engine technical reference; TAS is a separate product
with selectable CPU/NVDEC decoding and FFmpeg/neLux output. Previously
published VSGAN-tensorrt-docker campaigns retain their original metadata,
numbers, and figures. They are historical evidence under their recorded
contract, not measurements of TAS or a substitute for a fresh shared campaign.

The following result classes are kept separate:

1. `upstream-default` - each external product uses the scheduling defaults
   recorded from its pinned upstream version.
2. `tuned` - each external product uses a workload-specific configuration
   selected by its declared search and independent quality gate.
3. `trtexec diagnostic` - the inference ceiling without decode, colorspace,
   encode, or mux.

Video2X 6.4.0 supports Real-ESRGAN through ncnn and Vulkan, but its
[supplied model set](https://github.com/k4yt3x/video2x/tree/6.4.0/models/realesrgan)
contains the non-anime `realesrgan-plus` artifact at x4 while this matrix is
bound to the canonical `RealESRGAN_x2plus` x2 checkpoint, pinned ONNX-derived
TensorRT engines, and shared model-space captures. A future cross-backend
comparison may convert the same x2 weights to ncnn; until that artifact passes
the shared model-space and product-output gates, its FPS cannot support the
current same-model claim. The exclusion is a matrix-scope decision, not a
performance or quality conclusion about Video2X.

The VapourSynth source filter is a configuration choice. DGDecNV provides NVDEC
through a closed-source Windows-only AviSynth plugin made free on 2021-04-26. It
is absent from the documented vs-mlrt workflow and cannot
run in the Linux benchmark containers. It would not remove the H2D/D2H
transfers around `libvstrt` because VapourSynth graph frames enter and leave
inference in host memory.

The project always uses its production GPU-resident video path. The host
coordinator exposes only the selected host GPU to each GPU container. All
clients in the container use device 0, including the vs-mlrt producer and the
FFmpeg NVENC writer. NVML requires one visible device and records the original
host index in the environment. This remapping does not apply to a runner
started directly outside the coordinator.

The controlled benchmark profile uses TensorRT `11.2.1.2` independently of
the production release cycle. The benchmark CLI pins the `26.08-py3`
base for the project and vs-mlrt, which share a serialized engine. For exact
reproduction, also check out the revision recorded in the publication: the
base pin alone does not freeze Python dependencies. TAS retains its separately
pinned dependencies and native builder;
matching TensorRT versions does not imply identical CUDA, Python, or build
settings. Environment provenance, rather than this current configuration,
defines the runtime of each historical result.

## Workflow Separation

Benchmark execution is divided by purpose:

1. `project-only regression` runs only `trtvideo` through the same
   external timer, validation, and resource accounting used by comparisons. It
   supports before/after engineering decisions but cannot establish a
   competitor advantage.
2. `comparative campaign` rotates trtvideo, vstrt, and TAS runs by round and
   combines them only after inference/product-output gates pass and the
   preprocessing diagnostic is complete. This is the sole source of publishable
   competitor claims.
3. `diagnostics` includes `trtexec`, Nsight Systems, and per-stage profiling.
   Diagnostic timings are never mixed into project or competitor FPS tables.

Project, VapourSynth, and TAS implementations share the same measurement core while
retaining separate command and lifecycle adapters. Raw output is isolated under
`artefacts/benchmarks/project/`,
`artefacts/benchmarks/comparative/`, and
`artefacts/benchmarks/diagnostics/`.

## Workloads

Two x2 models are mandatory:

- `RealESRGAN_x2plus` - a heavy, model-bound workload;
- `2xLiveActionV1_SPAN` - a light workload that exposes pipeline overhead.

Both models are exported through Spandrel to static full-frame ONNX. The
canonical tensor contract is batch 1, RGB NCHW, FP32 input/output bindings, a
mixed-FP16 graph, and no tiling.

The canonical input is derived from the 70.088-second CC0 live-action
`Madrid-2021-05-06` source (`1920x1080`, VP9, approximately 60 fps). Its crowded
nighttime street scene contains people, camera motion, fine detail, and difficult
low-light texture. The preparation command deterministically drops frames with
FFmpeg's `fps` filter (`round=near`) before scaling, then retains exactly 1000
output frames at 24 fps. Two video-only H.264 inputs are prepared:

| Variant | Input | Output | Frames | FPS |
|---|---:|---:|---:|---:|
| 720p | 1280x720 | 2560x1440 | 1000 | 24/1 |
| 1080p | 1920x1080 | 3840x2160 | 1000 | 24/1 |

The input uses libx264 medium/CRF 18, `yuv420p`, limited BT.709, SAR 1:1, GOP
24, and `bframes=3`; the prepared stream is required to report FFprobe
`has_b_frames=2`. Input B-frames exercise ordinary decode reordering. The
separate benchmark output contract keeps NVENC B-frames disabled to guarantee
monotonic mux timestamps. Audio, subtitles, chapters, and user metadata are
absent. URLs, exact sizes, SHA256 hashes, licenses, attribution, temporal
sampling, and both B-frame values are stored in the workload and asset lock.
The downloadable source is compressed rather than a camera master; this does
not vary between implementations because every run consumes the same prepared,
hash-pinned H.264 asset.

## Inference Contract

Every comparative campaign requires:

```text
canonical ONNX SHA256 identical; engine SHA256 recorded per runtime
input/output dtype identical
static input/output shape identical
batch size = 1
full-frame processing
tiling disabled
execution profile recorded
participant-specific scheduling and I/O settings recorded
CUDA Graph state recorded
```

The project and vstrt use the same TensorRT 11 serialized engine. TAS uses its
own upstream builder and pinned runtime to build a separate engine from the
same canonical ONNX on the same GPU. The static shapes, batch, FP32 bindings,
and mixed-FP16 graph remain unchanged; `--half false` preserves the TAS FP32
boundaries rather than converting the prepared graph again. Building happens
outside the measured process. Engine hashes and actual runtime versions are
published per participant; separately built engines need not differ in bytes.

The TAS adapter may select the prebuilt engine, configure the declared NVENC
contract, assert the actual backend, and capture diagnostic tensors in a
separate process. It must not change inference, queues, CUDA Graph execution,
synchronization, or color conversion. Model downloads, implicit engine
rebuilding, and backend fallback during measurement invalidate the run.

Two initialization normalizations are explicit. The static engine declares
the processing shape: the adapter requires matching input width/height and
uses multiple 1 instead of TAS's `_detectRequiredMultiple` heuristic. For
static ONNX, probing square shapes 49..80 can yield its fallback of 16,
which would pad height 1080 to 1088 and violate the canonical engine shape.
Bypassing that heuristic does not modify pixels or the graph. Interactive
dependency installation is replaced by the image-locked bootstrap. Together
with prebuilt-engine lookup and P4/CBR settings these are benchmark adapter
normalizations, not an unmodified upstream CLI or a rewritten frame pipeline.

Source revision, image identity, adapter evidence, and Python, PyTorch,
TensorRT, neLux, and FFmpeg versions accompany the results.
Before warmup the TAS parent verifies the installed adapter and bundled
FFmpeg binary against the engine sidecar. Warmup and measured processes
report those verified hashes alongside their observed versions and backends.
Neither process reads the binaries again solely to hash them. The timer
still covers the complete child lifetime. Earlier runs included these
hashes in the child; do not adjust their reported FPS or pool revisions.

## Execution Profiles

vs-mlrt exposes the following scheduling profiles:

| Profile | vspipe requests | TensorRT streams | VapourSynth threads | CUDA Graph |
|---|---:|---:|---:|---:|
| vstrt `upstream-default` | auto | 1 | runtime default | off |
| vstrt `tuned` | explicit | explicit | explicit | explicit |

`auto` is not converted to a guessed host-dependent integer. The runner omits
the corresponding `vspipe --requests` or `.vpy` thread argument and lets the
pinned VapourSynth runtime resolve its own default. vs-mlrt keeps its
documented one-stream default.

Preset profiles reject conflicting scheduling overrides. Tuned mode requires
explicit vs-mlrt values for requests, TensorRT streams, VapourSynth threads, and CUDA
Graph, including explicit `auto` or `--no-cuda-graph` choices. Every resolved
value is written to the plan and measured-run manifest.

TAS profiles use different fields: `execution_profile`, `decode_method`,
`writer`, and `cuda_graph=true`. Its I/O-default profile is CPU decode with
the FFmpeg writer; tuned candidates cover CPU/NVDEC x FFmpeg/neLux. The
canonical model/precision and encoder are normalized in both profiles, so
`upstream-default` is not an untouched factory command. There are no fictional
VapourSynth threads or `num_streams` in a TAS profile, and its native CUDA
Graph is not disabled merely to match the project.

`python3.12 -m benchmarks step` accepts `--profile`; runner CLIs use
`--execution-profile`. Manifests, quality evidence, and campaign aggregation
record it as `execution_profile`.
Diagnostic/reference roles remain explicit in document types, implementation
metadata, and report structure rather than in the scheduling profile.

`upstream-default` is a vendor-default baseline, not a maximum-throughput claim.
In particular, vstrt keeps `num_streams=1` even when the GPU is not saturated.
The `tuned` profile uses a workload-specific two-stage adaptive search selected
by `benchmarks/workflows/canonical.json`. vs-mlrt uses automatic vspipe
requests and runtime-default VapourSynth threads while its search considers
`num_streams=1..8`; TAS uses the finite I/O grid described below.

For vs-mlrt, stage 1 is reconnaissance. Each stream count receives one run with CUDA Graph
disabled. RealESRGAN uses 300 measured frames and 30 warmup frames; SPAN keeps
1000 measured frames and 100 warmup frames. The search may stop after two
consecutive points are more than 1% below the best observed throughput, but it
must then measure stream 8 as a sentinel. A sentinel recovery greater than 1%
invalidates the early stop and requires every missing stream count. The three
strongest reconnaissance points form the shortlist. If stream 8 remains more
than 1% above every lower stream count, the upper boundary is unresolved and
the contract range must be expanded before selection.

A reconnaissance candidate that fails with a machine-verified TensorRT/CUDA
out-of-memory error establishes a resource ceiling rather than invalidating the
search. The failed point is not ranked. Its invalid suite, run manifest, stderr,
and stderr SHA256 are retained in `search-state.json`; the selector independently
revalidates the profile, stage policy, artifact paths, and OOM signature. Valid
stream counts before a directly encountered ceiling must be contiguous. When an
early-stop sentinel reaches the ceiling, the preceding decline must still satisfy
the declared patience rule. A CUDA error must come from the failing process,
not a successful warmup or another stage. Both warmup and measurement are
sampled separately. A failed warmup retains its own NVML trace and summary;
successful warmup samples never enter the measurement. Timeouts, independent
validation failures and unverified isolation are not memory ceilings.
If either process exits before one sampling
interval elapses, its own hashed CUDA OOM stderr can still establish a ceiling
when complete, clean NVML readings bracket the process and only the in-process
readings are missing. A missing output, an unfinished MP4, or a decodable prefix
that otherwise meets the media contract is consistent with that early exit.
For an incomplete MP4, TAS keeps the adapter log and evidence file but does
not require proof of successful execution. The run is still invalid. A bad
file alone is never OOM evidence. This does not yield FPS or energy evidence. Missing
boundaries, isolation failures, or thermal slowdown still invalidate the attempt.
Any non-OOM candidate failure remains fatal.

Stage 2 measures the shortlist from scratch; reconnaissance measurements are
not reused in its statistics. Every candidate receives three 1000-frame runs
and two more when the initial relative spread exceeds 1%. A final spread above
5% disqualifies only that candidate, and only if all required raw runs are
valid and reproduce the reported spread. It cannot set the peak for the 1%
tie-break or determine which stream count gets the CUDA Graph probe. If the
probe alone runs out of GPU memory, retain its verified OOM evidence without
an FPS point; the graph-off configuration remains eligible. Thermal errors,
missing runs and inconsistent evidence still invalidate the search. Every
measured run must preserve the workload,
input, ONNX, engine, image, encoder, revision, and complete media contract.

The selected vs-mlrt candidate is the lowest stream count within 1% of the confirmed
peak median end-to-end FPS, with CUDA Graph off preferred when the same stream
count remains peak-equivalent. This deliberately gives vs-mlrt the
most resource-efficient configuration that preserves its peak throughput.
Selection completion is proven by `search-state.json`: it records every
reconnaissance point, the stop reason, sentinel or resource-limit evidence,
shortlist, confirmation evidence, and graph probe. Missing evidence or an
unproven stop invalidates the search. Offline export replays this selection
from the recorded suites and individual run manifests. It checks the required
run counts, reproducibility, spread rule, shortlist and winner rather than
accepting a median computed from an arbitrary subset.

TAS first checks full quality for all four I/O configurations, then measures
each eligible point once during reconnaissance. The top three eligible points
(or all remaining points if fewer) receive independent confirmation under the
same 1000-frame 3+2 policy. Within 1% of the confirmed peak, lower median peak
VRAM wins, followed by lower median attributed CPU and stable candidate ID.
This tie-break deliberately favors the external product's resource use.
Completion requires evidence for the exhausted grid, not a stream sentinel
or an inferred extremum. A verified CUDA OOM is a resource limit of that I/O
configuration only; invalid thermal conditions are still fatal measurement
errors, not grounds to choose a different configuration.

Within one preflight the trtvideo reference and single-stream, graph-off
vs-mlrt control do not depend on TAS I/O. The first completed tensor gate
owns their captures; the first completed product gate owns their retained
MP4s. Later profiles reference the owners' hashed result files, without
copying captures or rewriting run manifests. Only a verified control can
be reused, even if TAS itself was disqualified. Each TAS profile still runs
its own captures, retained output (when inference passed), and comparisons.
No controls are shared across workload variants, sessions, or the independent
winner check. Completed schema-1 preflights remain readable as self-contained
evidence; do not mix partially completed layouts.
For both schemas the exporter checks the evidence for admitted and excluded
profiles. When product output was captured, the requested decoder and writer
must match the native TAS report. Warmup and measurement must use the recorded
engine, model and runtime, and process the requested frames. Decoded frame,
packet and comparison counts must cover the measured window. A profile
disqualified at inference does not need a product-output comparison.

During the 300-frame RealESRGAN reconnaissance pass, NVENC rate control does not
reliably converge. The observed bitrate is recorded but not validated. The
search assumes that residual NVENC workload differences do not change the
broad candidate ordering. Shortlisted candidates and all published results are
remeasured over 1000 frames with bitrate validation enabled.

After search, the selected pair runs exact-profile tensor-space diagnostics, shared-input
inference parity, and full product-output quality gates. A candidate-specific
inference or product-output failure is retained as disqualification evidence
and promotes the next confirmed candidate. If both external implementations instead
produce the same byte-identical invalid MP4, tuning stops with a common
product-path failure rather than attributing it to scheduling and exhausting
the shortlist. This winner check does not replace TAS's pre-search quality
check for each I/O path. Numeric preprocessing differences are diagnostic and never
disqualify a candidate. Sweep FPS is never published as a final product
comparison. Replay applies the same failure classification: a different
canonical input or a shared product-path failure cannot justify promotion.
For an inference rejection, selection, resume and export check the reference
and both candidates' capture manifests for the selected profiles. Each input
frame must have the same digest across all three. The output comparison must
agree with the recorded digests: identical bytes cannot justify a numerical
failure. Different bytes can still be numerically equal, as with signed zero.
Every output error must be reproducible from the recorded metrics and workload
thresholds. Retain the three manifests with the failed report; raw tensors
are not needed for replay.

For a product-output rejection, all three runs must match the selected
profiles and assets. Selection, resume and export check both competitors'
PSNR and SSIM against the workload thresholds and frame count, including
the reported reasons for rejection. An output identical to the reference
cannot fail, and identical MP4s cannot have different verdicts. Keep the run
manifests, metric logs, statistics and crops with the report. Replay does not
need the MP4s.

The project is not silently tuned during this search. Its profile is fixed in
the same contract to the best already verified production configuration:
`nvcodec` with CUDA Graph disabled. Changing that profile creates a new tuning
contract and requires a new sweep.

Ranking fails closed when any reconnaissance or confirmation candidate changes
the recorded CPU, GPU, driver, power-limit, persistence, or repository contract.
Candidate results from different execution environments therefore cannot be
combined into one tuned selection.

Selection, full quality, and the rotated campaign are performed separately for
720p and 1080p. A single-resolution final campaign remains evidence only. The
publication matrix is valid only when both resolutions passed full quality on
the same workload, repository revision, and GPU contract. This avoids using a
1080p quality result to justify a 720p performance claim.

Both matrix creation and publication verify the recorded SHA-256 against the
bytes they parse, then check the report type, workload, resolution and result.
Inference parity is a gate; preprocessing is a diagnostic. A matching digest
identifies an artifact, but does not make it the right evidence for a claim.

The selection records the search-state digest and the digests of the suites
and run manifests used to rank candidates. The matrix pins the selection,
search state, quality reports and campaign for each resolution. Winner profiles
must match the confirmed candidates and the measured campaign exactly.
Aggregation records each round's manifest digest. Export verifies those bytes
and repeats the same media, NVML, timing, stability and statistics checks before
writing a snapshot. Paths are relative to the canonical evidence tree, so the
whole tree can be moved without rewriting references. Older snapshots remain
readable; do not reconstruct missing digests to republish historical data.

Each profile has separate per-implementation, product-output, and campaign
directories.
A campaign stores its profile and exact vs-mlrt/TAS argument strings in an
immutable `campaign.config.json`; resume and aggregation reject a changed
configuration. The aggregator also requires every measured and product-output
manifest to use the selected execution profile and unchanged scheduling
parameters. Results from different profiles therefore cannot form one campaign.
Workflow state, search state, and campaign configuration from the previous
VSGAN participant contract cannot resume the TAS matrix. Preserve historical
artifacts unchanged and start a new namespace; do not migrate measured rounds.

Both TAS output backends and vs-mlrt's external FFmpeg encoder receive the same
NVENC output contract. TAS neLux output is not secretly replaced by a raw
FFmpeg pipe. The current project does not expose CUDA Graph; vs-mlrt defaults
to graph-off and tunes it explicitly, while TAS retains its native graph-on
execution. These are recorded implementation choices, not a shared on/off knob.

## Output Contract

A direct comparison requires matching:

```text
codec and pixel format
NVENC preset and tuning
rate-control mode
target/min/max bitrate and VBV buffer
GOP and B-frames
FPS and frame count
limited BT.709 color metadata
MP4 container, no audio/subtitles/chapters
```

The canonical target is H.264 `yuv420p`, P4/HQ, zero B-frames, a one-second GOP,
35 Mbps for 1440p, and 60 Mbps for 4K. Rate control is explicitly fixed to
single-pass CBR: target/min/max are equal, the VBV buffer holds two seconds of
bitrate, initial occupancy is one second, and lookahead plus spatial/temporal AQ
are disabled.

The output contract applies to requested encoder settings, not to
implementation-specific strict-CBR padding. FFmpeg NVENC may insert filler NAL
units while
PyNvVideoCodec may produce a lower actual bitrate for the same target. Reports
must publish actual bitrate and output size, retain the fixed 10% bitrate
tolerance, and disclose confirmed filler behavior. The project output is not
padded or assigned a content-dependent target solely to equalize file sizes.
The tolerance is enforced for full campaigns and product-output quality runs.
Reduced 120-frame smoke runs record actual bitrate but do not enforce an
average-bitrate threshold: the short encoder window is not rate-control
evidence and is never publishable.

An output is valid only after a complete decode and validation of resolution,
codec, pixel format, color tags, FPS, duration, frame count, B-frames, keyframe
interval, actual bitrate, and monotonic PTS/DTS. The full FFmpeg decode reports
the frame count with timestamp passthrough; the container's declared count
cannot substitute for it. Packet count and timestamps are checked separately.
The last GOP runs from the final keyframe through the end of the clip. It may
be shorter than a full GOP but cannot exceed the target by more than one frame.
These checks are outside the timed process. The trtvideo suite probes the input
once in the parent and checks each warmup and measured output independently.
The timed product process still opens and probes its own input.

The same full decode records one Murmur3 fingerprint per frame of native
luma (`measured.validation.observed.luma_murmur3`). The validation command
sets one video thread each for decoding and framehash output, outside timing.
This is a repeatability
check, not a cryptographic identity, a chroma check, or a perceptual metric.
File identity still uses SHA-256. A repeated suite must match its first run.
Aggregation checks all rounds of each implementation against its first round
and, for equal frame windows, against **that implementation's own** retained
quality run. Different products, configurations and clip lengths are not
expected to produce the same pixels. Export rechecks candidate repeats and
campaign rounds. The campaign stores the SHA-256 of each product's ordered
sequence of lowercase hexadecimal fingerprints, without separators.

A mismatch blocks acceptance even when throughput is stable. Live validation
keeps the affected MP4s, verifies their hashes and runs the full-clip and
per-frame PSNR/SSIM comparison on the first mismatching pair outside the
timer. These metrics help diagnose the difference; they cannot waive it.
An ordinary successful suite may discard outputs after the repeat check.
Rotated campaigns discard the warmup MP4 after each successful round and
retain the measured MP4 for aggregation. Failed attempts keep their files.
Standalone suites with `--keep-outputs` retain both MP4s.

## Quality Contract

Quality evidence has four distinct roles:

1. Source-model export conformance is a mandatory CPU preflight. One
   deterministic 16x16 RGB probe compares the original FP32 PyTorch checkpoint
   with an FP32 ONNX graph from the same exporter. It requires `max_abs <=
   0.0001`, `RMSE <= 0.00001`, and `PSNR >= 80 dB`; evidence is bound to the
   checkpoint, export contract, tool versions, and full-size FP32 ONNX hashes.
2. Shared-input inference parity is a mandatory gate. Every TensorRT runtime
   receives the exact same canonical FP32 RGB tensor and its output is compared.
3. Production preprocessing is a non-gating diagnostic. It measures the RGB
   tensors produced by each implementation's real decode/colorspace path.
4. Product-output parity is a mandatory gate. Decoded final MP4 frames are
   compared with PSNR/SSIM and retained visual crops.

Export conformance runs once during asset preparation, before TensorRT engine
builds. It is cached in the workload asset lock and never executes inside a
timed suite, tuned candidate, or campaign round. The runtime gates remain
necessary: export conformance catches a common ONNX defect, while shared-input
and product-output evidence cover TensorRT/runtime differences and the complete
video path.

For each resolution, asset preparation verifies the FP16 conversion receipt
against the conformance-checked FP32 bundle, the actual FP16 bytes, precision,
dimensions, scale, and the converter policy and library versions. The asset
lock includes that receipt and its hash. Canonical prepared FP16 files are
self-contained so downstream graph hashes identify all weights. A stale or
missing receipt requires `python3.12 -m benchmarks step prepare`; only affected FP16 variants
are reconverted when the FP32 exports are valid. `python3.12 -m benchmarks step verify` is read-only.

A pixel diff of only the final MP4 conflates model output, colorspace conversion,
and lossy encoding. VMAF or quality claims require a separate reference
degradation dataset and are not inferred from the throughput workload.

Tensor capture is a separate GPU acceptance job and never runs inside a timed
benchmark process. The canonical frames are zero-based indices `0`, `499`, and
`999`. Raw tensors use little-endian FP32 planar RGB with CHW layout.

The project reference runs its production `NVDEC -> SDR conversion -> TensorRT` path
and stores two boundaries:

```text
input:  normalized RGB immediately before TensorRT
output: RGB immediately after TensorRT, before clipping, YUV conversion, or encode
```

The capture uses the production SDR selector and adds synchronized device-to-host
copies at those boundaries. The resulting input is the canonical inference
tensor. The capture profile and measured lifecycle record `sdr_conversion`:
the actual `backend` (`fused-bt709-fp32` or `cvcuda`), `nvrtc_version` when
available during compilation, and `fallback_reason` when fusion was not used.
The project capture, retained output and all measured rounds must agree.
Do not infer a backend for historical results without this evidence.

For shared-input inference, the vs-mlrt VSScript reads the canonical FP32 CHW
file directly and copies its R, G, and B planes into a writable one-frame
`RGBS` clip. This bypasses container demux, BestSource video decode, and zimg
YUV-to-RGB conversion without asking a media decoder to interpret FP32 tensors.
The tensor captured immediately before `core.trt.Model` must be byte-identical
to the project reference; only the TensorRT output is compared with numeric
tolerances:

| Stage | Input rule | RMSE | p99 absolute error | Minimum PSNR |
|---|---|---:|---:|---:|
| model input | exact FP32 bytes | `0` | `0` | exact |
| model output | normalized RGB | `0.007843` (`2/255`) | `0.015686` (`4/255`) | `42 dB` |

The shared-input output limits allow small TensorRT-version differences while
rejecting a materially different engine result. `max_abs` remains diagnostic,
not an acceptance limit; non-finite inference tensors fail the gate. vstrt uses
the exact project engine. TAS receives the same shared tensors through its
native TensorRT class and its separately built engine. Its captured input
must likewise be byte-identical before comparing the output numerically.

The preprocessing diagnostic separately captures the actual RGB tensor before
TensorRT in each production graph: NVDEC and the selected SDR path for trtvideo,
BestSource/zimg for vs-mlrt, and the selected decode/color path for TAS.
It reports RMSE, p99,
PSNR, range extrema, and the fraction outside `[0, 1]`, but has no numeric
acceptance threshold. Every measured path nevertheless presents the model with
normalized RGB in `[0, 1]`: the project clips and rounds at the same U8
boundaries in the fused kernel and CV-CUDA path. VapourSynth applies `std.Limiter` after
zimg because float RGB otherwise preserves legal YUV/chroma excursions outside
the model domain. Decoder, chroma reconstruction, and nominal-range conversion
remain product-path choices; forcing approximate equality here would conflate
preprocessing policy with inference correctness. The final MP4 gate is what
prevents a different preprocessing path from silently reducing output quality.

The former combined model-space gate compared each product's production input
and output in one thresholded report. Legal luma excursions in the Madrid clip
exposed that this could reject different preprocessing semantics before testing
the model itself. The tensor-quality contract (`quality.model_space.contract_version`
3) separates exact shared-input inference from non-gating production
preprocessing. Reports from the former gate cannot satisfy this quality check.

Every raw tensor and capture manifest is size-checked and hashed. Reports
require identical video and ONNX hashes, immutable image IDs, clean repository
revisions, exact execution profiles, and matching frame sets. Captures from
different revisions or profiles cannot form one report.

Run `python3.12 -m benchmarks step tensor-quality`. It writes production and shared-input
captures plus `inference-parity.json` and `preprocessing-diagnostic.json` under
the ignored
`artefacts/benchmarks/comparative/quality/model-space/<profile>/` tree. A valid
inference report and a structurally complete preprocessing diagnostic are both
required evidence; preprocessing metric values do not affect acceptance.

Product-output parity uses one separate canonical retained-output run per
implementation. These runs use the workload warmup and the complete 1000-frame
canonical clip, independently of the shorter performance window, and are not
included in the rotated performance statistics. Each candidate MP4 is compared
with the project MP4 in one FFmpeg pass. Both metrics receive the same decoded
frames and stop at the shorter input rather than repeating its last frame:

```text
average PSNR >= 35 dB
overall SSIM >= 0.95
exactly 1000 compared frames
```

The same zero-based frames `0`, `499`, and `999` are extracted for manual
inspection. Two normalized crop rectangles are fixed in the workload manifest:
the center quarter and an upper-left quarter. FFmpeg decodes each product once
to generate its complete crop matrix. Run manifests, metric logs/statistics,
MP4 hashes, and every PNG crop are hashed in `product-output-parity.json`.
Each metric retains its own per-frame stats file; both reference the same
FFmpeg process log for that comparison.

`python3.12 -m benchmarks step quality-gates` runs tensor quality and product-output
quality. The campaign aggregator verifies all three reports against the
measured workload, input, ONNX, and engine hashes, as well as exact image IDs,
clean repository revision, and tensor-quality contract version. For
product-output evidence it reloads the original run manifests rather than
trusting only report metadata. It rechecks both exit codes, media validation,
the bitrate contract and GPU telemetry, and recomputes FPS from completed frames
and process wall time. It checks the tensor stages, dimensions and element
counts for each selected frame, applies the inference limits again and verifies
both MP4 metrics over the full clip. Exact matches use `exact: true` and a JSON
`null` PSNR, not a non-finite number. Preprocessing remains diagnostic only.
A stable campaign becomes publishable only when
inference and product-output gates are valid, preprocessing evidence is
complete, and every referenced artifact is unchanged.

Both the tuned matrix and the offline exporter recheck the final reports
against the workload, not just their status and hashes. They verify the
participants, capture profiles, SDR conversion, frame coverage and numerical
thresholds. A valid preflight cannot substitute for the final winner checks.
The exporter also validates the campaign configuration and replays the event
log against the required round order and idle times. Failed attempts do not
count as completed steps.

Before computing medians, check the observed codec, pixel format, B-frame
count and color tags on both warmup and measured outputs. Each lifecycle
duration must be non-negative, even if the three phases add up to wall time.
Per run, CPU time must reconcile with the user and system counters, core use
and available capacity. Mean power and energy per frame must agree with the
same integrated energy divided by process wall time and frame count, respectively.

## Timing Contract

Each warmup or measured video invocation and each diagnostic trtexec invocation
has a wall-clock deadline (default 1800 seconds). Set the positive integer
`TRTVIDEO_BENCHMARK_TIMEOUT_SECONDS` in the host environment to override it.
On expiry the runner kills the subprocess groups, preserves their logs and
marks the run invalid. The deadline does not truncate a valid FPS measurement.

The primary metric is full-process end-to-end FPS. An external monotonic timer
includes startup, decode, colorspace conversion, inference, encode, flush, and
mux.

Canonical frame budgets come from each Madrid manifest's `benchmark` section:

| Workload ID (manifest) | Warmup frames | Measured frames |
|---|---:|---:|
| [`realesrgan-x2plus-madrid-v1`](workloads/realesrgan_x2plus_madrid.json) | 30 | 1000 |
| [`liveaction-span-madrid-v1`](workloads/liveaction_span_madrid.json) | 100 | 1000 |

Both use `benchmark.contract_version` 2. The `v1` suffix identifies the
workload, not the measurement rules. The top-level `schema_version` describes
the manifest format; the [tensor-quality contract](#quality-contract) versions
the quality evidence independently.

RealESRGAN retains a 1000-frame measured window because the project's
PyNvVideoCodec encoder cannot request NVENC filler-data insertion. A trial
400-frame contract stayed below the preselected 10% startup-share limit but
failed the fixed output-bitrate acceptance gate. The shorter 30-frame warmup is
retained because it is a separate discarded process and was sufficient to
stabilize the measured workload. SPAN remains unchanged because startup already
accounts for 12.79% of the project's 720p wall time.

For a canonical run:

1. A separate discarded process handles the workload's warmup frame count.
2. A new process handles the workload's fixed measured frame count.
3. Three runs are accepted when full relative spread does not exceed 5%.
4. When any implementation exceeds 5%, two complete rotated rounds are added
   for every implementation to preserve equal sample counts and order balance.
5. After five runs, a result is stable when either the full range passes or the
   narrowest four-of-five subset passes the same 5% threshold. The latter is
   reported as `stable-with-one-outlier`, including the excluded round and
   value.
6. Five runs without an accepted four-run consensus remain unstable.
7. Product order rotates between rounds.
8. The same idle interval is observed between runs.

Raw values, median, min/max, and spread `(max - min) / median` are published.
All headline medians and resource statistics use all measured runs, including
an accepted outlier. The four-of-five subset affects only stability acceptance;
its spread and selected rounds are published separately.
Startup/context initialization, steady-state frame loop, and finalize/mux are
also recorded; these scopes do not replace full-process wall time. Cold-start
and warm-cache results are not mixed.

Each workload declares `benchmark.contract_version`. Every run manifest records
the corresponding `benchmark_contract_version`; campaign aggregation rejects
missing, non-canonical, or mixed versions. The final `campaign.json` publishes
the version so results from different frame-budget, preprocessing, or runner
contracts cannot be merged.

Lifecycle scopes use one boundary contract:

```text
process start -> first completed frame -> last completed frame -> process exit
```

- `startup` includes process launch, imports, model/context and video I/O setup,
  and first-frame latency;
- `steady-state frame loop` measures the interval between completion of the first
  and last frames;
- `finalize + mux` includes encoder drain, flush, container finalization, and
  process exit.

The project records frame boundaries directly from its loop using
`time.perf_counter_ns`. For `vspipe | ffmpeg`, the runner observes native
`vspipe --progress` for the first frame and producer-process completion for the
last boundary; the raw Y4M stream is not proxied through Python. The three scopes
exhaustively sum to the same external wall time. Each raw manifest records its
instrumentation method. The first positive vspipe progress count is timestamped
when received, even if the same read also contains the initial zero count.
This is not a GPU timestamp and does not change end-to-end FPS.

Project runs also record diagnostic checkpoints inside the coarse startup and
finalize scopes:

```text
pipeline construction
-> video probe
-> media-preservation preflight
-> TensorRT runtime initialization
-> decoder initialization
-> encoder initialization
-> frame loop
-> NVENC drain
-> mux input close
-> output-container finalization
-> cleanup
-> atomic output commit
-> reporting
-> process exit
```

These checkpoints do not change the external wall-time boundaries or headline
FPS. Tied timestamps retain pipeline order and produce zero-length intervals.
Raw run manifests publish them under `metrics.lifecycle.detailed`; project
suite and campaign summaries publish median checkpoint intervals as
`median_lifecycle_intervals_sec`. External products retain the common three-scope
contract because their internal lifecycle is not instrumented by this project.

Per-stage profiling and CUDA events are diagnostics and remain disabled in the
measured hot path. A successful smoke run with reduced parameters receives
`status: valid` but `publishable: false`.

## CPU Accounting Contract

CPU use is not derived from total host utilization. The runner takes two
`getrusage(RUSAGE_CHILDREN)` snapshots: after the discarded warmup, immediately
before the measured subprocess, and after all of its child processes have
finished.

Published fields:

- `user_time_sec` and `system_time_sec`;
- `total_time_sec`;
- `average_cores = total_time_sec / measured wall_time_sec`;
- `capacity_percent = average_cores / available_logical_cpus * 100`.

The primary metric is `average_cores`: `1.0` means one fully occupied core and
`2.5` means the equivalent of two and a half cores. `capacity_percent` is
normalized by the container's CPU affinity and is a supporting metric.

Accounting includes `trtvideo`, `vspipe`, FFmpeg, and other completed processes
in the measured pipeline. It excludes the discarded warmup, benchmark
controller, NVML sampler, and unrelated host processes. Unrelated CPU activity
can still increase wall time, so the canonical campaign runs without parallel
load and with identical CPU affinity.

This is an aggregate consumption metric, not a profiler attribution. For the
project runner it includes production orchestration, decoder callbacks,
compressed-bitstream writes, CUDA runtime/driver CPU time, and final FFmpeg
muxing. A value near `1.0` does not by itself prove that Python or the benchmark
harness keeps one core busy, nor does it distinguish useful host work from
runtime polling. `perf`, `py-spy`, or Nsight Systems must be used to attribute
that CPU time. Lifecycle scopes divide wall time only; they do not currently
divide CPU time by pipeline stage.

## Metrics

Comparative tables contain:

- median end-to-end FPS and wall time;
- median average CPU cores and share of available CPU capacity;
- average power and joules/frame;
- median per-run peak VRAM increase above the pre-run baseline
  (`nvml.memory.peak_delta_mib`), not total occupied device memory;
- output size and actual bitrate.

`trtexec` QPS is published separately as an inference-only ceiling and is not
combined with a product campaign from another revision or execution contract.
The workflow supplies the canonical FP16 ONNX path. Before GPU initialization,
the runner checks the engine and ONNX hashes, asset lock, static input and
output dimensions and FP32 bindings. Keep the suite's `engine.json` and
`assets.json` with its raw run manifests. Publication verifies these copies
against the workload and recorded hashes without requiring model binaries.
For each suite the exporter checks consecutive, unique `run-NN/manifest.json`
references, run indices and the positive, finite QPS recorded in both places.
The command and engine record use the same resolved checkout-relative path.
The exporter checks the device, timing output, warmup, flags and requested
iterations. It rechecks QPS and timing traces in retained logs, and counts
entries in `trtexec.times.json` when available. Measured counts must agree
with the request. Process time must cover warmup plus the measured queries
divided by QPS. The printed trace duration must agree with that interval
within 1 ms or 0.001%, whichever is larger, to allow for rounding.
Without an observed count, only the warmup lower bound applies. Neither
`--iterations` nor the legacy `processed_iterations` proves a measured count.
Each run must agree with the environment's power limit and have consistent
temperature readings.
The initial spread determines whether two additional measurements are
required. The final spread must satisfy the measured workload's limit.
Values, median, extrema and relative spread are recalculated from the run
manifests. A disagreement with the suite invalidates publication; a stored
`publishable` flag is not sufficient. JSON digests cover the bytes parsed.

One representative run includes an Nsight Systems trace for checking H2D/D2H
copies, stream gaps, CPU waits, PCIe traffic, and NVDEC/TensorRT/NVENC overlap.
The trace is not collected inside any measured campaign run. It wraps one
ordinary 120-frame SPAN 1080p `nvcodec` process with built-in stage profiling
disabled. The project runtime does not expose CUDA Graph. Opt-in NVTX ranges
label initialization, the frame loop, decode batches, color conversion,
TensorRT, NVENC, and mux. Collection uses CUDA, NVTX, OS-runtime, and NvVideo
tracing plus the selected GPU's video accelerator trace. CPU IP sampling and
scheduler context-switch tracing are disabled to avoid privileged container
execution. Profiler-affected FPS is never published. Collection records SHA-256
for both the trace and standalone SQLite database. Resume and export verify
these digests. The profile command's `--max-frames`, requested count, output
contract, decoded frames, packets and luma fingerprint count must all agree
before the frame count can be used as a denominator. The workflow and
publisher also require the canonical 120 frames at 24 FPS and check duration
and GOP spacing before opening SQLite. Shorter standalone traces are useful
for local analysis but cannot replace the workflow capture.

## Environment Contract

All engines and comparable results are built and measured on one physical GPU.
Driver, power limit, clocks, thermal policy, Docker image digest, display state,
and absence of unrelated GPU load are fixed between series.

The runner records an allowlisted environment:

- GPU model, compute capability, and VRAM;
- CPU model and logical core count;
- driver, CUDA, TensorRT, CV-CUDA, PyNvVideoCodec, FFmpeg, and Python versions;
- immutable image references and source revisions;
- power limit, clocks, temperature, and throttle reasons;
- repository commit;
- SHA256 of input, weights, ONNX, engine, and sidecar;
- sanitized commands and benchmark parameters.

Hostname, username, IP address, GPU UUID/serial, container IDs, absolute host
paths, and a complete environment dump are not recorded.

TAS quality preflight records the same static CPU/GPU contract used by run
identity validation: GPU index, model, compute capability, VRAM, driver,
power limit, persistence mode, CPU model, and logical core count. A short
Docker/NVML probe checks it before cached preflight reuse and before starting
or resuming a sweep, including when the workflow skips a completed preflight
step. A mismatch or unavailable probe stops execution before the first search
measurement. Recorded evidence can still be validated without a live GPU.
The export must use the preflight referenced by both selection and search
state. Its host GPU index, CPU/GPU contract, revisions, image IDs, adapter and
asset hashes must match the measured campaign. The container's local device
index is not a host identity.
This allowlisted contract cannot distinguish two physically different GPUs
with identical recorded fields; moving to another host still requires a fresh
session rather than reusing preflight or search results.

## Validity And Success

Measurements require a sample at or before process start, one at or after exit,
and at least one strictly inside the process. Every sample in this window must
report power, power limit, VRAM, GPU utilization, both process counts and the
throttle mask. Real timestamps must increase. A gap above five nominal intervals
(500 ms at the default 100 ms cadence) invalidates the run. The maximum gap
is recorded before clipping timestamps for integration. Missing coverage cannot
establish energy or peak VRAM, even if the boundary readings agree.

For saved measurements, the process duration in milliseconds cannot exceed
`(sample_count - 1) * max_sample_gap_ms` apart from a 0.001 ms rounding
allowance. This necessary condition does not replace checking the original
timestamps. Recorded process counts must respect the run's isolation limits.
For warmup and measurement, replay checks both dimensions, rational FPS,
duration (one frame plus one microsecond tolerance), keyframe count and GOP
spacing (one frame tolerance). First-keyframe, monotonic PTS/DTS and full
decode checks must be present and pass. The sampling interval must match
the workload, the power limit must match the session and the software cap
flag must agree with the throttle reasons. Replay also checks the temperature
range and recomputes peak VRAM increase from peak and baseline usage.
A short CUDA OOM is never a successful measurement.

Average and peak GPU utilization use only readings strictly between process
start and exit. The time-weighted trapezoidal mean holds the nearest interior
value to each edge. Isolation and baseline VRAM
require a pre-start reading, not the benchmark's own first active sample.
A missing throttle mask is recorded as JSON `null` and invalidates the run;
an empty list now means the mask was zero. Samples and summaries include
`board_limit` and `reliability` when the bindings name those bits. Remaining
bits appear as a hexadecimal mask, for example `unknown_0x800`. These entries
are diagnostic, not new rejection criteria. Older lists omitted unrecognized
bits and cannot prove that the mask was zero.

A run is invalid when assets/contracts do not match, output validation fails,
unrelated GPU activity is present, thermal/hardware slowdown occurs, the
environment changes, or the per-frame profiler is enabled. Reaching a
predefined software power limit is recorded but does not by itself invalidate a
run.

Success criteria are fixed before results are obtained:

- more than a 5% median FPS advantage is a confirmed speed advantage;
- a result within +/-5% is parity, followed by comparison of CPU, energy/frame,
  VRAM, and UX;
- losing by more than 5% on both workloads requires profiling and optimization
  before making a claim.

An individual suite always remains acceptance data, even with canonical
frames/runs. A comparative result is formed only by the rotated campaign runner.
The runner stores an append-only event log with actual order, UTC timestamps,
and observed idle intervals; the aggregator validates this log instead of
reconstructing order from directory names. Version 2 events record monotonic
timestamps for the start of the idle wait, step start and step end. A new
step after a completed one waits the full configured interval, including on
resume: unobserved downtime is not credited. UTC is descriptive, not a duration
clock. Do not resume across a reboot: a regressing monotonic clock or
overlapping steps are rejected. Each completed step must contain at least
the recorded wall time of its measured process, allowing one nanosecond
for timer precision. Version 1 events retain their original UTC
validation. The immutable config records the
execution profile and runner arguments used by every round. A campaign is
publishable only after product-output and tensor-space evidence match the same
profile, measured revision, and asset contracts.
