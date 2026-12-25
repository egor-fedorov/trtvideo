# Architecture

This document describes the internal architecture of `trtvideo`.
Public commands and model-preparation instructions are in
[`README.md`](../README.md), the testing strategy is in
[`TESTING.md`](TESTING.md), and measured performance results are in
[`PERFORMANCE_LOG.md`](PERFORMANCE_LOG.md).

## Project Scope

The project provides CLI tools for TensorRT-based video processing. Full-video
upscaling is currently implemented, while the structure allows additional
frame-local video workflows to be added later. Standalone image processing and
frame interpolation are outside the current scope.

The main component boundaries are:

```text
src/trtvideo/
  artifacts.py      staged writes and checks for conflicting artifact paths
  pinned_assets.py  verified downloads and cache publication
  benchmarking/     producer-side frame lifecycle markers
  cli/              argument parsing and command entry points
  compatibility/    model check workflow, evidence collection, and issue reports
  demo/             pinned demo assets, orchestration, and media validation
  diagnostics/      environment checks, stage timing, and profiler markers
  models/           ModelSpec, color domains, ONNX bundles, and export conformance
  pipelines/        typed process configuration, orchestration, and reporting
  runtime/          TensorRT execution, CUDA device identity, and tensor bindings
  video/            metadata, frame iteration, and SDR/HDR media contracts
    hdr.py         HDR input policy and required model domain
    geometry.py    sample aspect ratio and display rotation
    hevc_hdr.py    static HDR metadata in compressed HEVC headers
    inspection.py  FFmpeg/ffprobe observations for completed media
    nvcodec/       native GPU decode, frame processing and encode
      sdr_processor.py    SDR backend selection and fused frame processing
      frame_processor.py  CV-CUDA SDR conversion
      hdr_processor.py    P010 processing and content-light measurement
      kernel_module.py    NVRTC compilation and CUDA module lifetime
      sdr_bt709.cu        fused limited-range BT.709 conversion
      p010.cu             HDR conversion, tone mapping and light measurement
    output/        timed tracks, HDR signalling, remux, and atomic publication
```

The CLI does not discover models or engines automatically. The user explicitly
passes a static TensorRT engine through `--engine`.

Compatibility is a public workflow, not part of the per-frame pipeline. It
shares the installable package with the CLI so the production image can
check an existing static ONNX model without the export stack. It owns the
local resume journal and the separate, sanitized evidence intended for public
issues. Processing does not import it. See the [model contract](MODEL_CONTRACT.md#one-command-compatibility-check)
for the image requirements and what is safe to publish.

## Inference Lifecycle

The `trtvideo` command maps CLI arguments into an immutable `ProcessConfig` and
creates the only production orchestrator, `NvcodecPipeline`:

1. Verify that `--engine` and `--input` exist.
2. Use the FFprobe adapter to read resolution, FPS, frame count, bitrate, and
   color metadata into `VideoMetadata`.
3. Reject inputs outside the current media contract.
4. Preflight source-stream compatibility with the selected output container and
   reserve a same-directory temporary output.
5. Load the selected engine into `CvcudaTensorRTRuntime` on the requested
   `--gpu-id`.
6. Validate the model contract and ensure that the video size matches the
   engine input shape.
7. Initialize NVDEC, NVENC, and reusable CV-CUDA buffers.
8. Process frames, emit interval progress, and write timestamped NVENC packets
   to a private video-only MP4 (`TimedVideoTrack`).
9. Drain NVENC, check packet accounting, release the encoder and source decoder,
   then close the track. HDR light measurement, when required, opens a decoder
   for that finished track rather than keeping two decoder sessions alive.
   FFmpeg stream-copies the track with the source's non-video streams into the staged container.
10. Probe the staged output and verify track properties, geometry and the
    SDR or HDR contract. After cleanup, atomically replace the destination.
11. Emit the final summary and any requested profile or completion report.
    These run after publication, not as prerequisites for it.

There is intentionally no abstract base pipeline. After removal of the former
CPU-frame backend, inheritance only hid the order of one concrete workflow and
made speculative extension points part of the production design. The stateful
`NvcodecPipeline` now owns orchestration and the frame loop directly, while
delegating cohesive policies to typed collaborators:

- `pipelines/config.py` owns validated process configuration and domain errors;
- `pipelines/reporting.py` owns progress calculation, human rendering, and the
  versioned production result/progress serialization contracts;
- `video/metadata.py` owns the normalized video metadata value object;
- `video/probe.py` adapts FFprobe output without terminating the process;
- `video/color.py` owns SDR metadata normalization and CV-CUDA/FFmpeg mapping;
- `video/output/` separates preservation preflight, timestamped mux, and atomic
  output publication behind one stable package API;
- `diagnostics/profiling.py` owns isolated stage collection and report writing;
- `benchmarking/lifecycle.py` owns optional benchmark lifecycle markers.

This is composition around one real pipeline, not an abstraction for backends
that do not exist. A shared interface should be introduced only if a second
production implementation requires one.

## Model Contract And TensorRT Runtime

`CvcudaTensorRTRuntime` in
`src/trtvideo/runtime/cvcuda_tensorrt.py` owns the CV-CUDA tensors used by the
GPU-resident video path and does not import PyTorch. It:

- deserializes the TensorRT engine and creates an execution context;
- reads input/output tensor names, shapes, and data types;
- constructs `ModelSpec` and, before allocating buffers, verifies that the
  engine represents static, single-frame RGB upscaling with NCHW layout, batch
  size 1, and a uniform integer scale factor;
- preallocates `gpu_input` and `gpu_output` with packed rows for linear
  TensorRT I/O (see [binding precision](MODEL_CONTRACT.md#runtime-contract));
- checks both buffers' byte strides against the execution context before
  binding either address. NVDEC surfaces and other CV-CUDA buffers may remain
  pitch-padded; there is no per-frame layout check or copy;
- runs inference with `execute_async_v3` on a CUDA stream.

Internal callers write to `gpu_input` and call `execute()`, which returns the pre-bound
output without waiting; call `synchronize()` before reading it on the host.
The runtime owns one `cvcuda.Stream` and passes its native handle to TensorRT
and NVENC. This places preprocess, inference, postprocess, and encode work on
one ordered GPU stream without host-side waits between stages.

The internal `TRTVIDEO_NVTX=1` diagnostic switch adds Nsight Systems ranges
around pipeline lifecycle and GPU stages. It is set only by benchmark
diagnostic tooling. Ordinary inference does not enter the per-stage NVTX path,
and Nsight collection is never part of a measured benchmark campaign.

A TensorRT engine depends on the TensorRT version and GPU architecture. Rebuild
the engine after changing to an incompatible TensorRT container or GPU class.
Engine selection is explicit. Before TensorRT initialization,
`models/color_domain.py:require_model_domain` reads the selected engine's
sidecar and checks any declared domains against the requested processing path.
For a declaration, the runtime compares its expected SHA-256 to the buffer
passed to TensorRT, without reopening the file after verification. Legacy SDR
engines without a declaration do not require a digest. See the
[fallback and override rules](MODEL_CONTRACT.md#engine-color-declaration).

## GPU-Resident Video Pipeline

File: `src/trtvideo/pipelines/nvcodec.py`.

### trtvideo GPU-Resident Path

```mermaid
flowchart LR
  subgraph project_input_memory["Host memory"]
    project_input["Compressed packets"]
  end
  subgraph project_vram["VRAM"]
    direction LR
    nvdec["NVDEC"] --> pre["NV12 to RGB"] --> trt["TensorRT"] --> post["RGB to NV12"] --> nvenc["NVENC"]
  end
  subgraph project_output_memory["Host memory"]
    project_output["Compressed bitstream / mux"]
  end
  project_input --> nvdec
  nvenc --> project_output
```

The CLI and model-space capture call `create_sdr_processor` once per job.
It selects `FusedSdrFrameProcessor` for even-sized limited-range
BT.709 NV12 with dense FP32 NCHW input and output bindings. NVRTC compiles
the two kernels in `sdr_bt709.cu` to a CUBIN for the selected GPU. This path
waits for the decoder event on the runtime stream, writes the bound model
input directly, and reads the model output into a single encoder surface.
Missing NVRTC or an unsupported
target selects `NvcodecFrameProcessor` (CV-CUDA), as do other matrices,
ranges and binding types.
Kernel execution failures do not trigger a frame retry.

Both paths keep frames in device memory through NVENC. Only compressed packets
are written to the private track. The CV-CUDA conversion path works as follows:

1. `PyNvVideoCodec.ThreadedDecoder` decodes the compressed stream through NVDEC
   and returns an NV12 surface in device memory. If the first PTS is confirmed
   to be late for H.264 Matroska, the pipeline closes that session before
   opening a sequential demuxer and decoder on the processing stream. It
   checks the start again before submitting any frames, synchronizes before
   surfaces can be reused and drains delayed frames at EOF. Other probe and
   decode errors do not trigger this retry.
2. CV-CUDA wraps the decoded surface through its CUDA buffer interface. A
   zero-copy NHWC view crops any pitch padding without copying the frame.
3. `CvcudaFrameBuffers` and `CvcudaTensorRTRuntime` reuse preallocated RGB,
   NV12, and NCHW CV-CUDA tensors. Only limited-range jobs allocate the two
   scratch NV12 surfaces for range expansion and compression. Full-range jobs
   read the wrapped decoder surface and encode directly from the full-range
   NV12 output.
4. For limited-range input, CV-CUDA expands the Y and UV code ranges to full
   range on the GPU before converting NV12 to RGB with an explicit SDR color
   specification.
5. RGB is converted to the TensorRT input layout, then inference runs.
6. CV-CUDA converts the output RGB back to full-range NV12. Limited-range jobs
   compress Y and UV back to their video code ranges before encoding.
7. NV12 is passed to NVENC through PyNvVideoCodec.
8. Each decoded frame supplies its presentation timestamp. The encoder echoes
   a submission ID with each compressed packet, including delayed packets at
   flush. The low-level PyNvVideoCodec muxer writes these packets to a private
   video-only MP4 with their original spacing. Durations come from the next PTS
   or, at EOF, from the end of the video stream or the final packet duration.
   The header frame count is a hint, never a stop condition. A suspicious first
   decoded PTS is checked against the first display packets, not against zero.
   At EOF, a consistent count and video duration avoid another probe. Otherwise
   the last displayed packet is identified by PTS, not decode order. Matroska
   always uses the packet path because FFprobe may infer a video duration from
   longer audio. A count mismatch triggers one streaming scan of the selected
   video track to verify count and timing. Both the start and count checks
   exclude discard packets, such as MP4 edit-list preroll, without removing
   them from the decoder input. A stream-copy cut can leave the MP4 header
   slightly longer than the displayed video. Use the last visible packet's
   end only when the excess is less than that packet's duration, discard
   packets account for the entire count difference, and the visible packet
   count and last PTS match the decoder. Conflicting evidence fails before publication.
   This is not a full integrity scan of the input.
9. Once the track is closed, FFmpeg aligns the enhanced video and the source
   non-video streams on the same timeline and stream-copies them into the
   staged container, with faststart for MP4/MOV.

The trtvideo tensor-quality reference uses the same surface wrapping,
preprocessing and TensorRT enqueue as production. It stops before output
color conversion and encoding. The quality job copies only selected normalized
input and raw output tensors to the host after synchronization. External
inference parity then feeds exact copies of those input tensors into each
TensorRT graph; each implementation's normal decode/colorspace input is
captured separately as a non-gating preprocessing diagnostic.

Generic video concerns stay directly under `src/trtvideo/video/`:
`metadata.py` defines `VideoMetadata`, `probe.py` adapts FFprobe into that
contract, `fps.py` preserves rational frame rates, and `color.py` owns the normalized
SDR conversion contract. The `output/` package separates preservation policy,
timed packet writing, final remux, and atomic publication. NVIDIA-specific
bitrate, decoder lifetime, encoder policy, CUDA surfaces, and frame processing
live under `src/trtvideo/video/nvcodec/`. Both the reference and the measured
pipeline record the selected SDR backend, NVRTC version and fallback reason.

Surface readiness and surface lifetime are separate. For device-memory output
with `cuda_stream=0`, the pinned PyNvVideoCodec 2.2.4 decoder synchronizes its
stream before queuing the frame. The CV-CUDA path relies on that guarantee;
the fused path uses the decoder readiness event when supplied. Both use the runtime stream;
its native handle is also passed to TensorRT and NVENC. Before fetching the next
batch, the pipeline synchronizes this stream so the decoder cannot recycle a
surface still being read. **Holding Python frame objects is not a substitute
for this wait.** In a [delayed-release experiment](PERFORMANCE_LOG.md#2026-12-12---decoder-lifetime-and-device-copies)
the decoder reused the storage while the application still held the objects.
Recheck both readiness and lifetime if changing the decoder stream or SDK.

PyTorch remains available for model export but is not
imported by ordinary video inference. The CPU remains the orchestration layer
and writes compressed packets; full frames do not move between CPU and GPU.
This does not mean zero copies within VRAM: in the SDR trace the codec SDK
copied the Y and UV planes on the decoder and encoder sides. The application
views the decoded storage directly.
The intermediate MP4 is placed next to the output and removed after remux or failure.

`GPU-resident` describes frame residency, not a CPU-free execution model.
On the RTX 4060 Ti the host can occupy a core waiting for queued GPU work.
The processing CLI leaves CUDA scheduling untouched by default
(`--cuda-wait auto`). With `--cuda-wait blocking`, it sets only the scheduling
bits of the selected device's primary context before HDR capability checks
or TensorRT initialization. This policy is shared within the process, not
scoped to one stream. An already active context with a different policy
is an error; the pipeline never resets it. The result JSON records the
request, not a measurement of how long the thread slept.

With `blocking`, fused SDR also synchronizes the processing stream after
queuing any decoder event and before launching each input kernel. This gives
the host a place to sleep while the previous frame finishes instead of
stalling inside TensorRT enqueue. It does not synchronize the whole device.
The CV-CUDA fallback and HDR paths use the context policy without this extra
wait. All paths retain the decoder batch fence described above.
The [per-frame wait experiment](PERFORMANCE_LOG.md#2026-12-25---per-frame-waits-on-fused-sdr)
used direct TensorRT enqueue throughout, not CUDA Graph replay
([issue #9](https://github.com/egor-fedorov/trtvideo/issues/9)).

NVENC uses no B-frames. Rate control and GOP/IDR spacing use the positive
rational `avg_frame_rate`, falling back to `r_frame_rate` only if necessary:
the latter can describe the timestamp grid of a VFR clip. If neither rate
is usable, probing fails. The nominal rate does not set PTS. This provides a
seek-friendly output structure. Quality is controlled by an explicit
`--bitrate-mbps` value or by an automatic estimate derived from source bitrate:

```text
source_bitrate * (pixel_ratio * fps_ratio) ** 0.6
```

Automatic bitrate is a heuristic. An explicit bitrate fixes the target, not
the file size. Both targets must fit a two-second VBV buffer in an unsigned
32-bit field. The automatic estimate is checked once the engine dimensions
are known, before opening NVDEC or NVENC.

### VapourSynth Benchmark Path (As Measured)

```mermaid
flowchart LR
  subgraph measured_source["Host memory: source and preprocess"]
    direction LR
    bestsource["BestSource"] --> zimg_in["zimg / RGBS"]
  end
  subgraph measured_inference["VRAM: inference"]
    vstrt["TensorRT / libvstrt"]
  end
  subgraph measured_output["Host memory: postprocess and pipe"]
    direction LR
    zimg_out["zimg / YUV420"] --> y4m["Y4M pipe"] --> ffmpeg["FFmpeg"]
  end
  subgraph measured_encode["VRAM: encode"]
    external_nvenc["NVENC"]
  end
  zimg_in -->|"H2D 24.9 MB/frame"| vstrt
  vstrt -->|"D2H 99.5 MB/frame"| zimg_out
  ffmpeg -->|"H2D 12.4 MB/frame"| external_nvenc
```

The transfer labels are computed payload sizes for the declared FP32 RGBS and
YUV420 contracts at 1080p -> 4K. A measured SPAN 1080p Nsight trace found no
H2D or D2H copy in the `trtvideo` frame loop. Only compressed input and output
cross its host/device boundary.

This external lane describes the vs-mlrt benchmark path, not TAS. The active
TheAnimeScripter comparison uses its own CPU/NVDEC and FFmpeg/neLux I/O paths,
as specified in the [benchmark methodology](../benchmarks/methodology.md).

> The source filter is configurable. NVDEC decoding is available to VapourSynth
> through DGDecNV, a closed-source AviSynth plugin made free on 2021-04-26 and
> distributed only for Windows as `DGIndexNV.exe` and `DGDecodeNV.dll`. It has no
> native VapourSynth integration and is loaded through an AviSynth compatibility
> layer. DGDecNV is absent from the historically measured VSGAN image and the documented
> vs-mlrt workflow, and it cannot run in this benchmark's Linux containers. It
> would not remove the H2D and D2H transfers around inference: frames in a
> VapourSynth graph live in host memory regardless of where decode occurs.

## Media And Color Contract

SDR accepts 8-bit `yuv420p`/`nv12` and the full-range alias `yuvj420p`.
The latter implies `pc` when the range tag is absent; a conflicting explicit
range is rejected rather than silently rescaling the samples.
For explicitly tagged PQ or HLG HEVC
Main10, the user must select an HDR policy. In preserve mode, pitch-aware
CUDA kernels unpack and pack MSB-aligned P010 directly on the TensorRT stream.
The HDR processor compiles PTX for the highest virtual architecture supported
by NVRTC that does not exceed the device's compute capability. This lets the
driver JIT the PTX on newer devices. SDR CUBIN compilation still targets the
actual device. The HDR processor launches kernels through `cuda.bindings.driver`
and releases the module even if final synchronization reports an error.
The kernels resample chroma at its declared position and expose nonlinear BT.2020
RGB to a matching model, without an 8-bit intermediate. The NVDEC producer
event orders the read; NVENC consumes the output on the same stream.

Compressed HEVC headers are checked across the entire source before processing,
even for a frame-limited run. Static metadata may first appear later, and a
later conflicting message must reject the source before publication.
In preserve mode, mastering-display metadata alone can be inserted into each
random-access packet as the timed track is written. If the source also has
content-light metadata (or only content light), its replacement values are not
known yet: a separate pass decodes the staged NVENC output, calculates MaxCLL
and MaxFALL on the GPU and reads back two scalars. A bitstream remux then
inserts the regenerated light levels and any mastering metadata together.
All preserve paths verify the finished file's signalling before publication.

The explicit `tonemap` policy exposes SDR RGB to the model, never HDR pixels
with SDR labels. Its fixed profile converts ST 2084 to absolute display light,
or applies the BT.2100 HLG inverse OETF and 1.2 system gamma on a 1000-nit
display. It applies the [BT.2390 EETF](https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2390-12-2025-PDF-E.pdf)
to maxRGB in PQ space (black 0, target white 100 cd/m², default knee),
scales the linear channels together, transforms BT.2020 to BT.709 primaries,
clips to the target gamut, and applies the BT.709 OETF. PQ source peak comes
from nonzero MaxCLL, then mastering maximum, then 1000 cd/m²; signals above
the chosen peak are clipped. HLG always uses the nominal 1000-nit display.
The encoder receives 8-bit limited-range BT.709 NV12 and no HDR SEI.

When source metadata is absent, the pipeline uses safe SDR defaults: BT.709 for
HD/UHD and BT.601-compatible metadata for SD. On the CV-CUDA path, `AdvCvtColor` applies the
selected YUV matrix to full-range code values, so the pipeline explicitly
expands limited-range NV12 before RGB conversion and compresses the generated
NV12 before NVENC. Full-range input bypasses those range transforms. The output
must carry the expected `color_range`, `color_space`, `color_transfer`, and
`color_primaries` fields. The final probe does not substitute input defaults
for missing tags. Both `yuv420p` and `yuvj420p` can signal full-range output
with explicit `pc` range.

The two SDR paths use the same chroma filter. For left-sited input a luma
pixel equidistant from two chroma samples uses the left one. This produces
the same 2×2 nearest-neighbor expansion as centered input, not a phase-aware
linear interpolation. Unspecified siting takes the same path. Other explicit
positions are rejected. The output box filter is centered between two rows
and columns: signal `center` in the muxer and H.264/HEVC VUI, then check the
staged file. HDR preservation and tone mapping use their own filters.

With `--max-frames`, one more decoded PTS (without inference) supplies the
clip boundary when available. The copied streams use the same timeline.

The pipeline uses one media-preservation contract:

- the decoder opens a file rather than an explicit stream index, so probing
  requires exactly one non-cover video stream. Attached pictures are skipped
  when probing source metadata, timestamps and HDR headers. Explicitly
  interlaced SDR is rejected because the pipeline does not deinterlace;
- H.264 and HEVC require one stable sequence parameter set (SPS). FFmpeg
  stream-copies and filters compressed headers across the input, without a
  CPU frame decode. Identical repetitions are fine. This conservative check
  also applies to frame-limited runs because the native worker reads ahead
  and can abort or retain stale dimensions on reconfiguration. HDR uses the
  same pass for SEI. An invalid header stops the scan immediately. Other codecs
  have no SPS guard. SDR and HDR processors require NVDEC's native format and
  exact logical shape (`height * 3 / 2` rows by `width` samples). Row pitch may
  include padding. The HDR content-light pass checks the encoded output size,
  not the model input size;
- quarter-turn display rotation is attached to the replacement track; pixel
  aspect ratio is signalled in both the H.264/HEVC stream and the container.
  Non-default geometry is checked on the staged output before publication;
- every source audio, subtitle, data, and attachment stream is stream-copied;
- FFmpeg maps global metadata and chapters from the source. Nonempty global
  `title` and `comment` must match the staged output (case-insensitive tag names,
  exact values); other container-specific tags are best effort. The replacement video carries
  the source video stream's language, title, handler name and the dispositions
  `default`, `original`, `dub`, `comment`, `forced`, `hearing_impaired` and
  `visual_impaired`. Stale technical tags are not copied from that stream;
- no incompatible stream is silently transcoded or dropped.

A short FFmpeg preflight runs before TensorRT initialization. If the selected
container cannot represent one of the copied codecs, the command fails and
recommends MKV rather than processing the video and failing during final mux.
For a plain 8-bit H.264 MP4 going to H.264 MP4, preflight stream-copies one
source packet into a scratch MP4 instead of encoding a synthetic frame.
This requires a single video stream, no chapters, default display geometry,
and no special metadata or track properties. Other inputs, and any failed
packet-copy attempt, take the full encode-and-probe path: FFmpeg may exit
successfully even if a muxer discards a property. The final remux probes and
verifies the staged video track on both paths. MKV keeps distinct title
and handler names. MP4/MOV use one handler name and may mark the single video
track as default. An absent language and `und` are equivalent, as are an
absent handler name and the muxer's generic `VideoHandler`.
When `--max-frames` is used, chapters are omitted because their original
timestamps can exceed the shortened output. FFmpeg's `-to` does not shorten a
subtitle cue crossing the cutoff. For a limited run with subtitles, ffprobe
checks the end of every staged subtitle packet in its track's time base against
the shifted clip boundary. Missing durations and overruns prevent publication.
Full runs keep the original cues, including those longer than the video.

The MP4/MOV edit-list clock combines the video start, millisecond grid, clip
end and each source audio track's time base and sample rate. The least common
multiple grows only while it fits FFmpeg's signed 32-bit movie timescale.
Incompatible additional clocks can still incur rounding. The initial input
probe supplies these clocks and global tags without another source scan.

The final container is built at a same-directory temporary path. A successful
FFmpeg exit alone does not publish it: verification and pipeline cleanup must
also succeed before `os.replace` exposes it. An error inside this transaction
removes the staging file and leaves any previous destination untouched.
The standalone processing command handles a default `SIGTERM` by exiting with
status 143 through the same cleanup path. It does not roll back an already
published file or install a handler for embedded calls with explicit arguments.

## Profiling And Benchmarking

`--profile` prints isolated per-stage timings. `--profile-json PATH` enables
the same collector and writes mean milliseconds per frame under `stage_ms`.
The four JSON keys, in execution order, depend on the processing path:

| Processing path | Convert input | Inference | Convert output | NVENC call |
|---|---|---|---|---|
| SDR | `nv12_to_rgb` | `trt` | `rgb_to_nv12` | `encode` |
| `--hdr-mode preserve` | `p010_to_rgb` | `trt` | `rgb_to_p010` | `encode` |
| `--hdr-mode tonemap` | `p010_tonemap` | `trt` | `rgb_to_nv12` | `encode` |

Tonemapping is part of the input stage, not a fifth stage. Decoder waits,
encoder drain, and final remux are outside these four intervals.

GPU stages share five CUDA timing events for the lifetime of the frame loop.
After every profiled frame, the runtime synchronizes its CUDA stream and adds
the four elapsed intervals to the stage totals before reusing the events.
This deliberate frame-boundary barrier serializes the profiled path and
collapses the production path's cross-frame overlap between decode, CUDA work,
and encode.

The stage profiler starts after receiving a frame from the decoder and is not a
complete end-to-end process profile. It reports isolated stage costs under that
serialized schedule. The stage values must not be added together as a model of
real frame time, and the largest isolated stage may be hidden by overlap in the
normal path. Use the unprofiled benchmark for throughput and Nsight Systems for
pipeline overlap; stage-profiler results are not used for cross-product
comparisons.

Ordinary process reporting preserves the same distinction. Progress-window FPS
uses observed frame-loop wall time, not isolated frame-body timings. The final
completion document exposes `frame_loop`, `active_pipeline`, and
`pipeline_wall` separately; the last scope starts inside the production command
and therefore still excludes Docker and Python process startup. Human output is
sent to `stderr`, while `--result-json -` or `--progress-jsonl -` may own clean
`stdout`. The two versioned machine streams cannot share one destination.

The benchmark-image-only `benchmark-trtvideo` wrapper launches regular,
unprofiled `trtvideo` subprocesses: a discarded warmup followed by a measured
run. The external timer covers process startup, inference, encode, flush, and
mux. A parallel NVML sampler measures total GPU memory, power, utilization,
temperature, and throttle state without calls in the per-frame hot path. After
timing ends, the output is fully decoded and checked with FFmpeg/ffprobe, so
validation and hashing do not affect end-to-end FPS.

The trtvideo, vs-mlrt (VapourSynth) and TheAnimeScripter runners share one measurement core for artifact
layout, warmup handling, process timing, child CPU accounting, NVML sampling,
output validation, reproducibility checks, and suite summaries. They retain
separate command builders and lifecycle adapters: trtvideo and the TAS adapter
emit frame markers, while VapourSynth exposes progress and producer-exit
boundaries. The goal coordinator under `benchmarks/scripts/workflow/` reads a
strict workload/resolution matrix and expands `project`, `comparative`, `tuned`,
or `diagnostics` into ordered Python operations with explicit Docker argument lists. Successful high-level
steps are recorded against the exact repository revision, matrix hash, profile,
GPU id, and selected combinations, so resume skips only proven work.

Project, profile-specific comparative/tuning, and diagnostic evidence use
distinct artifact paths. `trtexec`, Nsight, and per-stage profiles remain
diagnostic and are never competitor rows.

The benchmark runtime is an optional Docker target. The production image
contains the main CLI and emits frame lifecycle markers, but it does not install `nvidia-ml-py`, expose
`benchmark-trtvideo`, or copy the benchmark harness. Reading and aggregating markers, checking benchmark
outputs against the workload contract, process orchestration,
NVML sampling, environment capture, suite policy, and evidence contracts live
under `benchmarks/scripts/`. Reproducible measurements use
`trtvideo:benchmark`.

## Static And Dynamic Shapes

The current video inference path is a static full-frame runtime: the engine
input shape must match the input video resolution.

Dynamic ONNX is supported at build time in two ways:

1. `prepare-onnx` creates static variants for specified resolutions.
2. `build-engine` accepts explicit `--min-shape`, `--opt-shape`, and
   `--max-shape` values.

A dynamic engine with an optimization profile can be built, but the current
runtime neither selects a concrete shape nor reallocates buffers. Therefore,
`trtvideo` requires a static engine.

Expected engine initialization failures raise `EngineError` subclasses:
loading and context creation raise `EngineLoadError`, and unsupported I/O
raises `EngineContractError` (including `TensorBindingError`). The exception
types can be imported without the GPU libraries. The pipeline translates
them into `PipelineError`; only the CLI prints the error and exits with code 1.

With TensorRT 11, FP16 is defined by ONNX tensor types rather than weak-typing
builder flags. `prepare-onnx --precision fp16` converts internal floating-point
tensors to FP16 and checks both bindings against the static source graph
after saving. The checkpoint exporter uses FP32 I/O. The video runtime also
supports true FP16 and mixed FP16/FP32 linear RGB bindings. `build-engine`
then compiles the prepared ONNX without a separate
FP16 flag.

`export-onnx` validates graph generation before any engine is built. It runs a
small deterministic RGB tensor through the original Spandrel/PyTorch model and
an FP32 ONNX graph produced by the same export path, then enforces shape,
finite-value, RMSE, maximum-error, and PSNR limits. The source output determines
the uniform integer scale, and every full-size export must preserve it.
Successful evidence is bound to that scale, the checkpoint hash,
exporter/tool versions, and generated static FP32 ONNX hashes. Preparation
links its source bundle to each generated bundle; the builder retains this
link alongside the identity of the ONNX it actually consumed. The bundle
covers graph bytes and all referenced external weights; the engine sidecar's
legacy `model_sha256` still hashes only the graph. Compatibility reports verify
these links outside inference and all performance timing.

## Known Limitations

- Only full-frame video upscaling with batch size 1 is implemented.
- Runtime dynamic-shape inference is not supported.
- Dynamic HDR, interlaced video and 4:2:2/4:4:4 inputs are unsupported.
- Automatic bitrate does not guarantee a target file size or visual quality.
- The stage profiler deliberately synchronizes every frame. It provides
  isolated stage costs, not an additive decode-to-mux breakdown or a throughput
  measurement.
- TensorRT engines must be rebuilt after an incompatible TensorRT or GPU change.
