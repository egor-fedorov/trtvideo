# Performance Log

Historical record of comparable performance changes and cross-hardware scaling
observations. See `README.md` for current commands and `benchmarks/results/` for
publication evidence. New entries must identify the change or observation, the
measurement contract, the gain or regression, and the evidence location. Keep
entries in reverse chronological order.

Only detailed entries that still explain the current runtime are retained here.
Experiments against removed interfaces or superseded media contracts are
summarized at the end; their full text remains available in Git history.

Commit identifiers dated before 2026-07-30 were recorded before the July 2026
privacy rewrite. They remain immutable labels from the original measurement
records but are not expected to resolve in the rewritten history. Current
publication evidence must come from one clean post-rewrite revision.

## 2026-12-25 - Per-frame waits on fused SDR

**Use a per-frame stream wait for fused SDR with `--cuda-wait blocking`.**
Keep `auto` as the default. Compared with the context-only control in the same rounds,
the extra wait saved another 0.814 logical CPU cores on RealESRGAN at a
0.05% FPS cost. SPAN saw no further CPU savings and lost 0.33% FPS.

| Madrid 720p model | Frames | CPU cores: auto / context only / per frame | FPS: auto / context only / per frame | Cores saved vs auto | FPS vs auto |
|---|---:|---:|---:|---:|---:|
| RealESRGAN x2plus | 120 | 1.031 / 0.904 / 0.090 | 3.107 / 3.106 / 3.104 | 0.941 | -0.10% |
| LiveAction SPAN 2x | 1,000 | 0.505 / 0.080 / 0.080 | 32.209 / 32.169 / 32.056 | 0.424 | -0.44% |

These are **prototype measurements** on a dedicated RTX 4060 Ti (165 W)
and i5-12400F. The [experiment at `6960fc4`](https://github.com/egor-fedorov/trtvideo/blob/6960fc49c96068661deb12555f721f00a9dded14/docs/TESTING.md#per-frame-wait-experiment)
used fresh CLI processes, direct TensorRT enqueue and fused BT.709 FP32
conversion. The prototype combined the blocking context policy with one
stream wait before each input kernel. All three kept the decoder batch
fence. Six 17-frame runs primed the cache, then each model ran all six
orders of the three arms. CPU use is process-tree CPU time divided by
spawn-to-exit wall time. The three values per metric are independent
medians; the deltas are medians of differences within each round.

Both models passed the predefined criteria: at least 0.2 cores saved
versus `auto`, lower CPU use in at least five of six rounds and no more
than 3% median FPS loss versus either control. RealESRGAN also met the
same CPU targets versus context-only blocking. SPAN's paired CPU increase
of 0.0007 cores was within its 0.05-core allowance.

All 42 MP4 files passed full decode and timing checks and matched the
earlier outputs byte-for-byte per model and length. No foreign GPU work
or disqualifying slowdown flags were sampled. A separate correctness
check of the integrated CLI reproduced the 17-frame outputs in both
modes, plus 1,000 SPAN frames and 120 RealESRGAN frames in `blocking`.
Its timings are excluded.
[Trial data, thresholds, telemetry and hashes](measurements/2026-12-25-rtx4060ti-cuda-frame-wait.json).

## 2026-12-25 - CUDA wait policy with fused SDR

**Context-only blocking reduced CPU use in all eight measured pairs, but
only SPAN met the CPU savings target.** This test preceded the per-frame
wait experiment above. The opt-in `--cuda-wait blocking` is useful for
background jobs, not a way to increase throughput or a guarantee of
freeing a full CPU core.

| Madrid 720p model | Frames | Logical CPU cores, auto / blocking | End-to-end FPS, auto / blocking | Paired cores saved | Paired FPS change |
|---|---:|---:|---:|---:|---:|
| LiveAction SPAN 2x | 1,000 | 0.500 / 0.079 | 32.190 / 32.160 | 0.421 | -0.12% |
| RealESRGAN x2plus | 120 | 1.031 / 0.904 | 3.108 / 3.105 | 0.128 | -0.10% |

The [predefined test](TESTING.md#within-host-cuda-wait-ab) required **each**
model to save at least 0.2 logical cores, reduce CPU in at least three of
four pairs and lose at most 3% FPS. The series was valid but **below target**:
RealESRGAN saved 0.127 to 0.128 cores per pair. The two policy columns are
independent medians. The last two columns are medians of the four paired
differences, calculated before rounding.

On a dedicated RTX 4060 Ti (165 W) and i5-12400F, both policies used the
native CLI, direct TensorRT enqueue and fused BT.709 FP32 conversion to
produce 1440p H.264 at 12 Mbps. Each run started a fresh process. CPU is
process-tree CPU time divided by spawn-to-exit wall time. The four 17-frame
checks primed the cache and were excluded from the comparison. The CUDA
context flags matched the requested policies. No foreign GPU work or
disqualifying slowdown flags were sampled. All files passed full decode and
timing checks and matched byte-for-byte per model and length.

The earlier wait experiments preceded fused SDR. This test did not vary
the conversion path or isolate the source of the remaining CPU use. It
does not replace the published comparative results.
[Run times, CPU seconds, telemetry and hashes](measurements/2026-12-25-rtx4060ti-cuda-wait.json).

## 2026-12-12 - Verify the engine bytes passed to TensorRT

**Keep the single read for correctness, not a claimed speedup.** With an
SDR declaration, the runtime verifies the exact buffer it deserializes.
That also removes a separate read of 1,610,900 bytes for SPAN or 73,557,332
bytes for RealESRGAN x2plus here, not necessarily physical disk I/O.

On a dedicated RTX 4060 Ti, a native CLI probe compared this path with
hashing the file separately before loading it on the same revision. Each
row below covers eight alternating pairs of fresh processes, 17 Madrid
frames each, 720p24 to 1440p H.264 at 12 Mbps. Only the CUDA cache varied
between cache scenarios. Positive paired medians favor the single read.

| Model | CUDA cache | To first host frame marker: ms saved (wins) | Spawn to exit: ms saved (wins) |
|---|---|---:|---:|
| SPAN | Primed | +0.40 (4/8) | -0.42 (4/8) |
| SPAN | Empty | +3.26 (6/8) | +16.56 (7/8) |
| RealESRGAN | Primed | +5.18 (5/8) | +30.39 (6/8) |
| RealESRGAN | Empty | -1.76 (3/8) | +7.62 (7/8) |

Neither metric met both thresholds in any row: at least 20 ms saved and
7/8 wins. The two longer control pairs per model gave FPS deltas of
-0.45% and +0.05% for SPAN (1,000 frames), +0.01% and -0.02% for
RealESRGAN (120 frames). These are a regression screen, not proof of
equivalent throughput. All outputs matched byte-for-byte per model and length.

In the 17-frame single-read runs, median time from the last host frame
marker to loop exit was about 29 ms for SPAN and 301 ms for RealESRGAN.
That includes pending GPU work, **not** encoder flush. Flush took about
3 ms, codec release and track close 13-14 ms, SDR remux and checks
100-102 ms, and CLI return to process exit 97-105 ms. These timings do
not cover HDR light-level measurement. See the [paired observations and
phase definitions](measurements/2026-12-12-declared-engine-startup.json).

## 2026-12-12 - Decoder lifetime and device copies

**Keep the stream wait before fetching the next batch.** On an RTX 4060 Ti
with PyNvVideoCodec 2.2.4, a 65-frame Madrid SPAN 720p to 1440p trace showed
719 ms in nine host waits. GPU work overlapped those waits. The eight gaps
between batches on the processing stream summed to just **1.14 ms** in a
1,947 ms frame loop (0.058%). This is not a whole-GPU idle measurement.

An experiment retained the previous eight Python frames and waited on
their CUDA event only after submitting the next batch. It shortened the
gaps but **corrupted frames**. At zero-based index 6 the decoder surface
already contained frame 23. Increasing the decoder buffer from 8 to 16 or
24 changed the substituted frame to 31 or 39. The shipped path did not show
this fault. A 17-frame check that synchronized on every frame passed, but
snapshots queued on the same stream and checked after the 65-frame run
showed 16 substitutions before inference. This differs from the
[earlier experiment](#2026-12-01---earlier-decoder-batch-release-did-not-consistently-improve-sdr-throughput),
which waited before fetching another batch.

All 300 device-to-device copies in the original trace were attributable to
the codec SDK: 170 on the decoder worker including read-ahead, and 130
inside the encoder's `CopyToDeviceFrame_aligned`. Their summed device time
was **1.89 ms**, not necessarily on the critical path. A decoder-only trace
reproduced the input copies. With 2,556 visible output bytes and a 2,560-byte
pitch, the encoder copied only visible bytes. No application copy was removed.
See the [traces, frame comparisons and copy counts](measurements/2026-12-12-decoder-lifetime-and-copies.json).

## 2026-12-12 - Bound frame timing storage

The frame loop and stage profiler now accumulate durations rather than storing
one float per frame. In a CPython 3.12.13 `tracemalloc` check, the old list
and summary slice peaked at **84.3 MiB** for 2,160,000 synthetic frame times
(10 hours at 60 FPS). The streaming accumulator retained 320 bytes at 10,000
frames and 344 bytes at the end; its peak including the JSON-ready summary
was **1,048 bytes**. The post-warmup mean differed by less than 1e-15 seconds.

The test generated `(i % 31 + 1) / 1000` seconds per iteration from index zero,
excluded one warmup frame and restarted tracing between implementations.
These are traced Python allocations for timing only, not process RSS, VRAM,
or a measurement of video throughput.

## 2026-12-09 - Enable fused limited-range BT.709 on RTX 4060 Ti evidence

On a dedicated RTX 4060 Ti (165 W), four alternating 1,000-frame SPAN Madrid
720p to 1440p pairs all favored the integrated fused path. Median process-wall
throughput rose from **31.90 to 32.35 FPS** (median paired gain **1.41%**).
Median sampled peak process VRAM fell from **1238 to 1152 MiB**. Four separate
17-frame pairs with fresh CUDA caches added a median **10.8 ms** wall time.
Output MP4s matched byte-for-byte at both lengths.

The [timings, hashes and thresholds](measurements/2026-12-09-integrated-sdr-ab.json)
were published together. Git does not show the exact cutoffs before the
run. The evidence applies to this GPU and software stack (TensorRT
11.5.0.63), with limited-range BT.709, dense FP32 bindings and 12 Mbps H.264.
Four wins are useful engineering evidence, not significance at 5%: with
independent, equally likely signs the one-sided probability is 1/16.

The fused path was slower in three short pairs. Excluding the first pair
changes the median overhead from 10.768 to 12.969 ms. This measures the
entire process, not NVRTC compilation alone. The original data lacks the
raw NVML series needed to verify gaps and masks retrospectively.
Use the [versioned A/B procedure](TESTING.md#within-host-sdr-ab) for future
checks; these results do not replace the comparative benchmarks.

## 2026-12-08 - Integrated SDR candidate on RTX 4060 Ti

Two 65-frame SPAN traces on Madrid 720p show **5 + 5 to 1 + 1** color-kernel
launches per frame, with 28 inference kernels in both arms. The fused trace
had no frame-loop device-wide sync calls; nine stream synchronizations
remained. Both output files were byte-identical. These are launch counts,
not an end-to-end speedup or a claim that the CPU stopped waiting.
See the [trace evidence](measurements/2026-12-08-integrated-sdr-trace.json).

## 2026-12-05 - CUDA waits and fused SDR on RTX 4090

On an RTX 4090 / Ryzen 7 5700X3D at its stock 450 W limit (ECC enabled),
blocking CUDA waits freed CPU time but did not increase throughput. Both arms
used direct TensorRT enqueue. The table shows independent medians for three
pairs, plus the FPS change within each pair in execution order.

| Madrid 720p workload | Logical CPU cores, auto / blocking | End-to-end FPS, auto / blocking | Paired FPS changes |
|---|---:|---:|---|
| SPAN, 1000 frames | 1.143 / 0.352 | 94.52 / 94.21 | -2.41%, -0.26%, -0.32% |
| RealESRGAN x2plus, 120 frames | 1.092 / 0.401 | 8.238 / 8.186 | -0.93%, -0.24%, -0.63% |

The SPAN fusion experiment used a **prototype with precompiled PTX**, not
the integrated runtime. Timing included module loading but not compilation.
Median throughput rose from **94.08 to 96.33 FPS**. Fusion won all four pairs;
the median paired gain was **2.29%** (range 2.14% to 2.79%). The median sampled
peak for the compute process fell from 1817 to 1736 MiB; individual reductions
were 82, 82, 14 and 80 MiB. A separate 65-frame Nsight trace found **10 to 2**
color-kernel launches per frame; inference stayed at 27. Trace times were not
used to calculate FPS.

All measured outputs matched byte-for-byte within each workload. The synthetic
test also matched at the FP32 model input and the NV12 encoder surface.
Neither long series showed thermal or hardware slowdown; ordinary power
capping occurred. These are within-host comparisons, not new public benchmark
numbers. Keep CUDA scheduling unchanged. The second positive fusion result
supports testing a production candidate, but only limited-range BT.709 with
dense FP32 bindings has been covered; it does not justify removing CV-CUDA.
[Paired process timings, telemetry, hashes and trace](measurements/2026-12-05-rtx4090-wait-and-sdr-fusion.json).

## 2026-12-05 - SPAN workspace on an 8 GiB RTX 3070

The same static SPAN 720p mixed-FP16 ONNX built at optimization level 5
with both workspace limits on a physical 8 GiB RTX 3070 (driver 580.126.09,
TensorRT 11.5.0.61). Each setting ran once in a fresh container without a
persisted timing or CUDA JIT cache.

| Workspace limit | Cold build incl. container startup | Sampled peak board VRAM | 24-frame smoke |
|---|---:|---:|---|
| 8 GiB (default) | 88.345 s | 1041 MiB | Passed |
| 1 GiB | 88.074 s | 1055 MiB | Passed |

Both outputs were 2560x1440 H.264, limited-range BT.709, with exactly
24 frames and the source PTS and durations. FFmpeg measured **46.23 dB
PSNR / 0.991749 SSIM** between the decoded outputs; they were not identical.
The cap did not lower sampled board VRAM in this test: it limits tactic
workspace, not total allocation. This verifies the default for this model
and stack, not for larger models, and one build per setting does not establish
a speed difference. Defaults and comparative benchmarks are unchanged.
[Environment, samples and hashes](measurements/2026-12-05-rtx3070-span-workspace.json).

## 2026-12-03 - CUDA wait policy on RTX 3090

On Madrid SPAN 720p, blocking instead of default CUDA waits lowered median
process-tree CPU usage from **1.125 to 0.312 cores**, but throughput also fell:
55.61 to 54.72 FPS (independent medians). The three paired FPS changes were
-1.92%, -1.61% and -1.35%. Both arms used direct TensorRT enqueue. The
17-frame controls were excluded; all six 1000-frame outputs were byte-identical.

On RealESRGAN x2plus, a separate repeat after idle yielded three clean
120-frame pairs. Blocking reduced median CPU use from **1.081 to 0.293 cores**;
median throughput went from 5.639 to 5.620 FPS. Paired FPS changes were -0.07%,
-0.32% and -1.53%. None of the 1,400 telemetry samples flagged thermal or
hardware slowdown; the ordinary software power cap was active (peak 56 C).
All six measured MP4s matched the initial series and passed frame count, PTS
and SDR color checks.

The initial series is retained separately. Its third RealESRGAN pair was
excluded because 11 samples flagged SW thermal slowdown near process boundaries
despite a zero thermal-counter delta. The repeat recorded timestamps bracketing
each child process to verify sample attribution.

The idle RTX 3090 used its stock **370 W** limit, Xeon E5-2666 v3, driver
580.126.09 and TensorRT 11.5.0.61. Same application checkout (`5c98bb2`),
workloads and AB/BA/AB ordering as the 4060 Ti experiment below; the engines
were built on this GPU. This is a within-host wait-policy comparison, not a
new competitive benchmark or a reason to change the default.
[Process times, exclusions and hashes](measurements/2026-12-03-rtx3090-cuda-wait.json)
and [issue #9 follow-up](https://github.com/egor-fedorov/trtvideo/issues/9#issuecomment-7385960858).

## 2026-12-02 - Keep the current 4K P010 packing kernel on RTX 4060 Ti

A shared-memory tile reduced isolated kernel time from **0.369 to 0.296 ms**.
Splitting luma and chroma instead increased it to 0.523 ms and roughly doubled
DRAM reads. Neither finding alone establishes a throughput gain.

On the same 1080p PQ clip and diagnostic x2 engine, four unprofiled pairs of
512-frame processes alternated current/tile order. Tile FPS changed by
+8.48%, -0.43%, +0.12% and -0.41% (median **-0.15%**, first pair retained).
All eight MP4 files were byte-identical. Keep the existing kernel on this
evidence; no production change or new public FPS claim. Full-pipeline Nsight
captures changed decoded frames and were excluded from parity and throughput.
See the [kernel counters, paired FPS and output hashes](measurements/2026-12-02-p010-packing.json).

## 2026-12-02 - CUDA wait policy on RTX 4060 Ti

Blocking the host thread while it waited for the GPU freed nearly one CPU
core on both models. It also cost about 1% of SPAN throughput in each of
three paired runs. These are **wait policies, not CLI modes**: the regular
CLI leaves CUDA scheduling at its default (auto on this host). Only the
diagnostic wrapper requested blocking waits on the inactive primary
context. Both paths used direct TensorRT enqueue, not CUDA Graph replay.

| Workload | CPU cores (auto / blocking) | End-to-end FPS (auto / blocking) | Paired FPS change, blocking vs auto |
|---|---:|---:|---:|
| SPAN 720p, 1000 frames | 1.089 / 0.134 | 32.692 / 32.383 | -1.26%, -0.94%, -1.05% |
| RealESRGAN x2plus 720p, 120 frames | 1.030 / 0.099 | 3.065 / 3.060 | -0.52%, +0.03%, -0.16% |

Madrid 720p24 to 1440p H.264 at 12 Mbps; RTX 4060 Ti 16 GB at its stock
165 W limit, i5-12400F, driver 620.73.04, TensorRT 11.5.0.61, checkout
`5c98bb2`. After a short smoke, three pairs of fresh processes alternated
order (AB/BA/AB) without a profiler. Cores are process-tree CPU seconds
divided by elapsed seconds; FPS includes startup and exit. The columns
give the median for each policy, not the median of the paired differences.
All six measured MP4s per model matched byte-for-byte, with the expected
frame count, presentation timestamps and color tags. Power capping occurred;
thermal and power-brake counters did not increase.

The [issue #9 experiment](https://github.com/egor-fedorov/trtvideo/issues/9#issuecomment-7346041822)
was followed by the RTX 3090 and RTX 4090 measurements above. This local result does
not change the production default or the published benchmark numbers.

## 2026-12-02 - Count benchmark output frames in the full decode

Validating one retained SPAN output took **2.58 s instead of 19.72 s**
after removing the second software decode from `ffprobe -count_frames`.
CPU time (validator and children) fell from **41.16 to 24.03 CPU-s**.
This saves post-run time; it does not change benchmark FPS or GPU time.

The test ran `validate_output` from `4f3b330` and the single-decode version
in the same TAS benchmark container (FFmpeg 6.1.1, i5-12400F), without a
GPU. The Madrid SPAN 720p winner-quality MP4 was 1000 H.264 frames at
2560x1440/24, SHA-256 `bbab78ba3c8ab14c52e4cac46a20a3cc916da79069db0ecad49042245173b27c`.
After an unmeasured warmup pair, four pairs alternated order. Wall times were
19.66–19.79 s before and 2.57–2.60 s after. Both versions matched the
original media-validation report on every run, including packet and keyframe
counts, timestamp checks and bitrate.

## 2026-12-02 - Time to first RealESRGAN demo output

On an RTX 4060 Ti 16 GB and i5-12400F, the five-second Jacqueville demo
reached a validated MP4 **65.8 s sooner** at builder optimization level 3
than at the default level 5. Nearly all of that difference was engine build
time, not video inference.

| Builder level | Docker start to validated report | Build command | Process command |
|---|---:|---:|---:|
| 5 (default) | 178.7 s | 116.2 s | 38.2 s |
| 3 | 112.8 s | 50.2 s | 38.7 s |

One run per setting, in table order, on the same checkout (`4f3b330` tree),
TensorRT 11.5.0.61, driver 620.73.04, 8 GiB workspace, four OpenMP
threads. Both runs started a fresh offline container with only the pinned
weights and source video cached. They prepared the input, exported ONNX,
built with empty engine, timing and CUDA JIT caches, processed all 120 frames,
and validated the result. Image pull and asset downloads are not included.
The only command change was appending `--opt-level 3` to the demo's
`build-engine` subprocess. Both used the same prepared input and ONNX
(graph SHA-256 `23babda3822a6a0b0c799d1017b73b9730bc42d8233b02bb266c751f3b5421cb`).

Both outputs passed the demo checks for 2560x1440 at 24 FPS, retained
limited-range BT.709, and had identical video timestamps and AAC packets.
All-frame FFmpeg comparison of the decoded pictures gave **44.44 dB PSNR
and 0.987025 SSIM**: the images were close but not identical. This is not a
general throughput or quality comparison; the demo and builder defaults
remain unchanged.

## 2026-12-02 - SPAN engine builder settings

On one RTX 4060 Ti (16 GB, TensorRT 11.5.0.61, CUDA runtime 13.5),
lowering the optimization level from 5 to 3 roughly halved one cold build
of the same SPAN 720p mixed-FP16 graph. The three engine-only throughput
ranges overlap. These are local observations, not end-to-end video FPS.

| Optimization level / workspace | Cold build | Engine throughput, three runs (queries/s) | Decoded video vs default (PSNR / SSIM) |
|---|---:|---|---|
| 5 / 8 GiB (project default) | 99.9 s | 35.21, 35.11, 35.09 | Reference |
| 3 / 8 GiB | 50.0 s | 35.25, 35.15, 35.12 | Identical on all 24 frames |
| 5 / 1 GiB | 92.5 s | 35.12, 35.04, 34.99 | 43.37 dB / 0.986312 |

Builds ran once per setting, in table order, each in a fresh container
without a saved timing or CUDA JIT cache. Times include container startup.
The ONNX was `liveaction_span_720p_fp16.onnx`, SHA-256
`24e89c6b0fea7b0fd11c02ca0f45fed82d0d94c5df7450461702a3c0d9589d0a`.
Each engine ran three times with `trtexec --loadEngine=... --warmUp=1000
--duration=4 --noDataTransfers`. FFmpeg PSNR/SSIM used the first 24 frames
of the prepared Jacqueville demo after identical processing and encoding;
all outputs had the same timestamps. This compares final pictures, not
pre-encode tensors. A 1 GiB workspace cap on this card does not simulate
an 8 GB GPU. Neither the demo nor the benchmark defaults changed.

## 2026-12-01 - Single decode for product-output quality metrics

On an i5-12400F with FFmpeg n9.1, comparing the retained RealESRGAN 1080p
trtvideo and vs-mlrt outputs (120 frames at 3840x2160) took **2.615 s**
with separate PSNR and SSIM passes on `633d115`, versus **1.352 s** with
one decode per input. These are wall-time medians for the metric calls,
including log collection, not inference FPS or total campaign time.

After one unmeasured warmup pair, four pairs with alternating order took
2.602/1.376, 2.615/1.350, 2.615/1.351 and 2.618/1.353 s (old/new).
Every run returned 45.072569 dB PSNR and 0.992123 SSIM; each per-frame stats
file was byte-identical across runs. Inputs were the `trtvideo/output.mp4`
and `vstrt/output.mp4` under `artefacts/benchmarks/trt112-integration/realesrgan-1080p/120/`.
The [FFmpeg integration test](../tests/integration/test_product_output_metrics.py)
checks per-frame and aggregate parity without those local artifacts.

## 2026-12-01 - Skip the mastering-only HDR track rewrite

HDR preserve now inserts known mastering-display metadata when the encoder
writes a random-access picture. On an RTX 4060 Ti, four alternating pairs
against `acaaca2` processed 512 synthetic PQ frames from 1080p to 4K with
a diagnostic x2 engine. The interval from closing the timed track through
final mux and validation fell in every pair: **247 to 200 ms** by arm median.
Paired end-to-end FPS changed by a median **+1.24%** (range -0.41% to +2.38%).
This is a local finalization saving, not a general model throughput claim.
All coded pictures, decoded frames, timestamps and per-picture HDR metadata
matched; the MP4 bytes differ because the old rewrite repeated headers.

With source content-light metadata (CLL), retain the finished-track decode:
the measured output MaxCLL/MaxFALL was 10000/8492 nits, not the input's
1000/300. The 120-frame output was byte-identical to baseline. Also retain
the full compressed input header scan under `--max-frames`: metadata first
appearing after the requested prefix can change how that prefix is processed.
[Per-run timings, stage costs and parity evidence](measurements/2026-12-01-hdr-preserve-passes.json).

## 2026-12-01 - Fusing SDR conversion on SPAN: local prototype

On the RTX 4060 Ti, a diagnostic pair of kernels converted limited-range
BT.709 NV12 directly to/from SPAN's FP32 bindings. The prototype kept the
existing U8 rounding points and 2x2 chroma aggregation; it did not test a
new color policy. CV-CUDA still owned the buffers. The production path was
unchanged.

| Madrid 720p to 1440p | CV-CUDA | Fused prototype |
|---|---:|---:|
| GPU launches/frame, pre + post | 5 + 5 | 1 + 1 |
| Preprocessing GPU kernel time/frame | 0.091 ms | 0.031 ms |
| Postprocessing GPU kernel time/frame | 0.717 ms | 0.261 ms |
| Sampled peak process VRAM | 1238 MiB | 1158 MiB |

Kernel times sum the CUDA launches issued within each stage's NVTX range,
averaged over 65 frames. TensorRT itself took about 31 ms/frame in both traces.
Counting one logical read and write per materialized pass gives 204.3 versus
59.3 MiB/frame for the two color stages together; this is **not** a DRAM-counter
measurement. Neither the trace nor that estimate was used to compute FPS.

Across four alternating pairs of fresh 1000-frame processes, the median
**paired** FPS gain was **1.85%** (range 1.18–2.34%). Median throughput by arm
was 30.06 versus 30.57 FPS. PTX compilation was outside timing; module loading
was inside. In a separate 65-frame run the two input plane wrappers and their
view construction took 12.8 microseconds/frame on the host (median). The data
do not justify optimizing those Python objects on their own.

All eight MP4s were byte-identical; packet PTS and durations matched the source.
A separate synthetic test with a padded source and rounding-edge values also
matched exactly at the model input and encoder surface. This only tests parity
with the current path, **not** its accuracy against an independent color
reference. The RTX 4090 replication above also favored fusion. Broader
color/FP16 coverage remains outstanding; this is not evidence to drop CV-CUDA.
[Paired timings, trace and parity evidence](measurements/2026-12-01-sdr-fusion.json).

## 2026-12-01 - Lower VRAM for full-range SDR

Full-range SDR needs neither the NV12 surface for input range expansion nor
the one for output compression. Allocate both only for limited-range input.
Pixel conversions and the encoder handoff are unchanged.

| RTX 4060 Ti, median MiB | Full-range before / after | Limited-range before / after |
|---|---:|---:|
| SPAN 720p to 1440p, sampled peak for the CLI process | 1290 / 1282 | 1238 / 1238 |
| 1080p to 4K, memory added by FP32 frame-processor construction only | 178 / 162 | 178 / 178 |

Baseline `f06b846`. For each range, three alternating pairs encoded the same
65 Madrid frames to H.264 at 12 Mbps after a separate 17-frame smoke pair.
NVML sampled the CLI PID every ~10 ms. The full-range source was VP9, the
limited-range source H.264; compare **within** each range. All paired MP4s
were byte-identical with source packet timestamps and durations preserved.

The second row used two pairs of fresh processes per range, without decode,
inference or encode; it is **not** a 4K pipeline peak. The two omitted surfaces
account for 6.6 and 14.8 MiB of pixel storage at the respective sizes before
allocator rounding. These are memory savings, not a measured FPS gain.
[Per-process measurements and hashes](measurements/2026-12-01-sdr-range-vram.json).

## 2026-12-01 - What remains after the output is committed

The benchmark interval `reporting_started_to_process_finished` starts **after**
the MP4 is committed and ends when the parent reaps the CLI process. For Madrid
SPAN 720p it was [159 ms on the 4090](../benchmarks/results/rtx-4090/tuned.json)
and [154 ms on the 3090](../benchmarks/results/rtx-3090/tuned.json). Neither
number measures the cost of printing the report alone.

On the RTX 4060 Ti at `140278c`, five alternating pairs of fresh processes per
model encoded the first 17 frames of Madrid 720p. Both arms used the benchmark
flags (quiet, lifecycle JSON, no profiling) and the benchmark runner's external
wait. Only the diagnostic arm added timestamps inside the child. Medians in ms:

| Model | Whole interval, unmodified CLI | Whole interval, instrumented | Reporting | End of reporting to pipeline return | CLI return to process exit |
|---|---:|---:|---:|---:|---:|
| SPAN | 154.4 | 171.7 | 0.14 | 20.9 | 148.1 |
| RealESRGAN | 208.9 | 224.6 | 0.16 | 91.4 | 134.1 |

Three additional runs per model enabled the human summary and result JSON:
reporting took about 0.3 ms. Releasing the pipeline's runtime-engine reference
took 4.7 ms for SPAN versus 80.5 ms for RealESRGAN. Most of the remaining
time was **after** the CLI returned; these markers cannot distinguish Python
finalization, native libraries and OS cleanup there. A single 1000-frame SPAN
pair measured 149.5 ms unmodified and 161.5 ms instrumented for the whole
interval. Output hashes matched across arms, and packet timestamps and
durations matched the source. Keep normal resource release and process-lifetime
FPS; no runtime or benchmark change is justified by these timings.
[Per-process evidence](measurements/2026-12-01-process-exit.json).

## 2026-12-01 - One final stream probe for HDR outputs

On the RTX 4060 Ti setup below, HDR preserve and tonemap read the same staged
file twice: once to verify track preservation after remux and once to check
color. Both checks now use the same stream metadata. Preserve still inspects
the HEVC bitstream for static HDR metadata before publishing the file.

| Output from PQ input | Remux through final verification, before | After |
|---|---:|---:|
| Preserve, HEVC Main10 | 193.0 ms | 156.6 ms |
| Tonemap, H.264 SDR | 105.2 ms | 73.0 ms |

Medians of six alternating pairs after a warmup pair per mode, against
`07ab7cf`. Each fresh process encoded nine VFR frames with audio using the
same identity engine. All paired outputs were byte-identical; video PTS and
AAC were preserved. This saves one probe **per HDR file**, not per frame.
Ordinary SDR processing already used one final probe.

To separate the other costs, we replayed the production remux command on
actual Madrid SPAN 720p-to-1440p NVENC tracks, on a warm filesystem. Eight
alternating pairs per length differed only in `+faststart`. The table shows
median subprocess times; the paired difference is already included in FFmpeg.

| Frames | FFmpeg with faststart | FFmpeg without | Paired faststart cost | Final ffprobe with faststart |
|---:|---:|---:|---:|---:|
| 17 | 61.5 ms | 59.7 ms | 1.3 ms | 46.8 ms |
| 1000 | 145.5 ms | 129.0 ms | 15.7 ms | 48.8 ms |

Keep the remux and `faststart`: the raw NVENC tracks lacked the required
color tags. Removing only `faststart` preserved packet hashes and timestamps
but moved the MP4 index behind the media. [Paired timings and output hashes](measurements/2026-12-01-final-remux.json).

## 2026-12-01 - Shorter preflight for plain H.264 MP4

On the RTX 4060 Ti setup and Madrid SPAN 720p input described below, replacing
the synthetic encode and scratch-track probe with a one-packet MP4 stream
copy cut median preflight time from **73.7 to 41.7 ms**. The baseline was
`88ecfef`; both arms used the same runtime image and engine. Each fresh
process encoded the first 17 frames to H.264 at a 12 Mbps target. After one
smoke run per arm, six pairs alternated order; elapsed times are milliseconds.

| Pair (first arm) | Full preflight | Packet preflight | Full process (before / after) |
|---|---:|---:|---:|
| 1 (before) | 77.2 | 44.8 | 1627 / 1579 |
| 2 (after) | 70.6 | 39.6 | 1602 / 1566 |
| 3 (before) | 72.5 | 41.2 | 1608 / 1546 |
| 4 (after) | 81.6 | 41.9 | 1621 / 1562 |
| 5 (before) | 72.9 | 41.5 | 1615 / 1571 |
| 6 (after) | 74.6 | 44.9 | 1618 / 1587 |

All 14 outputs were byte-identical (SHA-256 `247df3c2ee274b2d123529a36ed8de105231c7bb4e48f8d6e683c627ca981df5`).
All 17 packet timestamps and durations matched the source. This saves work
once per eligible process; it is not a frame-loop or comparative FPS result.

## 2026-12-01 - Earlier decoder batch release did not consistently improve SDR throughput

Local desktop experiment, not a comparative campaign. At `0e95e91`, the SDR
pipeline keeps each batch of eight NVDEC surfaces until the processing stream
finishes. A prototype recorded one reusable, timing-disabled CUDA event after
the last frame's preprocessing, before TensorRT enqueue. It waited for that
event before fetching the next batch; early exit and teardown still waited
for the stream. CUDA wait policy was unchanged.

RTX 4060 Ti at 165 W, driver 620.73.04, TensorRT 11.5.0.61, CV-CUDA 0.19.0,
PyNvVideoCodec 2.2.4. Each run processed all 1000 Madrid SPAN 720p frames to
1440p H.264 at a 12 Mbps target. Four adjacent pairs alternated order. FPS is
frames divided by fresh process lifetime, without a profiler; CPU cores are
process-tree CPU time divided by the same lifetime. The [per-process timings
and artifact hashes](measurements/2026-12-01-decoder-batch-fence.json) also
include the short-clip measurements below.

| Pair (first run) | Stream wait FPS | Event wait FPS | Paired change |
|---|---:|---:|---:|
| 1 (stream) | 29.473 | 29.539 | +0.22% |
| 2 (event) | 29.613 | 29.767 | +0.52% |
| 3 (stream) | 29.478 | 29.112 | -1.24% |
| 4 (event) | 29.535 | 29.535 | <0.01% |

Median CPU use was 1.082 cores with the stream and 1.099 with the event.
All eight MP4s were byte-identical (SHA-256 `21a55f4d7d1141d66edf8a2ba670be0c1e18d886aef7377e63e11011d8503c46`);
all 1000 packet timestamps and durations matched the source.

Separate 65-frame Nsight traces explain why host wait time is misleading.
At the eight full batch boundaries, the host spent about 32 ms per stream
wait, but the mean gap between the last encoder conversion kernel and the
next frame's first preprocessing kernel **on the processing stream** was
only 0.28 ms (0.13 ms with the event). Across the traced process, time inside
`cudaDeviceSynchronize` grew from 1.77 s to 1.99 s. The event shortened one
wait, not the underlying GPU work. **Keep the stream fence** on this evidence;
neither HDR nor faster GPUs were measured.

**Short-clip costs.** A separate diagnostic used three fresh 17-frame runs
per model on the same host, with an explicit SDR engine declaration, warm
filesystem cache and video-only MP4. Median elapsed milliseconds:

| Operation | SPAN (1.6 MiB engine) | RealESRGAN (36.5 MiB engine) |
|---|---:|---:|
| Read engine and compute required SHA-256 | 1.17 | 22.78 |
| Read engine again, excluding deserialization | 0.53 | 6.01 |
| Preflight output container | 75.30 | 72.58 |
| Remux and verify video track | 109.16 | 108.39 |

Avoiding a second read would not eliminate the required hash. On these short
clips, investigating a safe fast path for video-only MP4 has more potential;
the figures do not justify skipping stream-preservation checks in general.

## 2026-09-08 - TAS comparison on TensorRT 11.2.1.2

Fresh Madrid sessions on RTX 3090 / Ryzen 5 5600 at 350 W and RTX 4090 /
Ryzen 7 5700X3D at 450 W measured trtvideo, vs-mlrt, and TheAnimeScripter
from clean revision `b5bf437e17813ea2f6fc1b268a479b612f83dc08`. All three
use TensorRT 11.2.1.2; TAS replaces VSGAN from the August publications.
Each final process measures 1000 frames, including startup and finalization,
after independent search, confirmation, and quality gates.

| Workload | Input | RTX 3090 trtvideo / fastest external | Difference | RTX 4090 trtvideo / fastest external | Difference |
|---|---|---:|---:|---:|---:|
| RealESRGAN_x2plus | 720p | 6.216 / 6.328 vs-mlrt | -1.77% | 10.443 / 10.399 TAS | +0.42% |
| RealESRGAN_x2plus | 1080p | 2.795 / 2.831 vs-mlrt | -1.27% | 4.469 / 4.515 vs-mlrt | -1.02% |
| SPAN | 720p | 55.782 / 55.174 vs-mlrt | +1.10% | 100.149 / 91.755 TAS | +9.15% |
| SPAN | 1080p | 26.181 / 25.301 TAS | +3.48% | 48.569 / 46.419 TAS | +4.63% |

FPS units apply throughout. Only RTX 4090 SPAN 720p exceeds the predeclared
+/-5% parity band against the fastest external product. TAS selects native
NVDEC decode and neLux output for every workload. On RTX 4090 SPAN it uses
2.14/2.22 CPU cores and 2313/3926 MiB peak VRAM, compared with vs-mlrt's
11.63/11.78 cores and 6693/13854 MiB. trtvideo remains lower at 0.74/0.57
cores and 1753/2805 MiB.

This narrows the interpretation of the August scaling observation below:
trtvideo's RTX 4090 SPAN gaps against vs-mlrt remain +19.15%/+24.98%, but
against TAS they are +9.15%/+4.63%. Host processing/transport remains a
plausible limitation of the measured VapourSynth path, not a universal
explanation for all competitors. The sessions change the TensorRT stack,
engines, participant set, and measurement conditions relative to August;
they are not a controlled runtime-version A/B, and no FPS change is attributed
solely to the TensorRT update.

The 36 RTX 3090 and 42 RTX 4090 retained final runs pass validation. Twelve
thermal-invalid attempts on RTX 3090 and three failed attempts on RTX 4090
(two CUDA failures and a TAS hang) were archived and retried, not included in
medians. RTX 4090 RealESRGAN 1080p uses five rounds and retains a vs-mlrt
outlier: 5.49% full spread, 1.49% four-of-five consensus spread. Confirmation
versus final medians differ by at most 0.338% on RTX 3090 and 0.204% on RTX
4090. These controls do not erase retry history or prove failure-free operation.
Both Nsight traces retain zero frame-loop H2D/D2H copies.

Evidence: [RTX 3090](../benchmarks/results/rtx-3090/README.md) and
[RTX 4090](../benchmarks/results/rtx-4090/README.md), exported from
`08092026-3090-tuned_diagnostics` and `08092026-4090-tuned_diagnostics`.

## 2026-08-18 - Cross-GPU SPAN scaling (historical participants)

Independent, validated Madrid sessions measured trtvideo, vs-mlrt, and VSGAN
on an RTX 3090 with a six-core Ryzen 5 5600 and on an RTX 4090 with an eight-core
Ryzen 7 5700X3D. Before the RTX 4090 measurement, the working hypothesis was
that additional host CPU capacity would reduce the external SPAN path's gap.
The observed direction was the opposite.

| SPAN input | RTX 3090 difference | RTX 4090 difference | `trtvideo` scaling | Fastest external scaling | TensorRT ceiling scaling |
|---|---:|---:|---:|---:|---:|
| 720p | +0.97% | +17.89% | 1.79x | 1.53x | 1.92x |
| 1080p | +3.28% | +25.49% | 1.86x | 1.53x | 1.94x |

The fastest external result increased its attributed CPU use from 5.88/8.15
cores at 720p/1080p to 11.83/12.17 cores. Its GPU utilization fell from
89.89-92.91% to 75.62-80.95% while the TensorRT-only ceiling nearly doubled.
Available CPU core count therefore does not explain the RTX 3090 near-parity
result by itself.

The observation is consistent with resolution-dependent, per-frame host
processing and transport overhead becoming a larger fraction of wall time as
inference gets shorter. It does not isolate PCIe transfer latency: CPU, GPU,
power policy, and complete host differ between sessions, and the external path
was not captured in Nsight Systems. The resulting forward hypothesis is limited
to SPAN-like light models where GPU compute improves faster than the
host/transport path; RealESRGAN remains a compute-bound parity result.

Historical evidence (the current paths now contain the September TAS sessions):

- [August RTX 3090 snapshot](https://github.com/egor-fedorov/trtvideo/blob/b5bf437e17813ea2f6fc1b268a479b612f83dc08/benchmarks/results/rtx-3090/README.md)
- [August RTX 4090 snapshot](https://github.com/egor-fedorov/trtvideo/blob/b5bf437e17813ea2f6fc1b268a479b612f83dc08/benchmarks/results/rtx-4090/README.md)

## 2026-07-29 - Corrected color path and streaming mux baseline

At this revision the GPU path expanded limited-range NV12 Y/UV code values
before CV-CUDA RGB conversion and compressed generated NV12 before NVENC.
NVENC packets streamed into a long-lived FFmpeg mux process with source-stream
preservation, MP4 `faststart`, and atomic output commit enabled. This was the
July mux implementation, not the [current timestamped-track path](ARCHITECTURE.md#inference-lifecycle).

Benchmark:

- Revision: `ba8d2b0`.
- Workload: canonical SPAN `720p -> 1440p`.
- Pipeline: NVDEC -> range expansion -> CV-CUDA -> TensorRT -> CV-CUDA ->
  range compression -> NVENC -> streaming FFmpeg mux.
- GPU: RTX 3090.
- Workload size: 100 warmup frames and 1000 measured frames.
- Runs: three standalone runs; all passed the canonical output contract.
- Quality: upstream-default model-space and product-output gates passed with
  the shared production processor.

| Metric | July 29 baseline |
|---|---:|
| Median end-to-end throughput | 56.236 FPS |
| Relative spread | 0.170% |
| Median startup | 0.846 s |
| Median steady-state frame loop | 16.553 s |
| Median finalize | 0.398 s |
| Mux input close + mux finalization | 0.192 s |

This supersedes the earlier standalone streaming-mux numbers, whose outputs
were produced before the limited-range correction. Those measurements are not
retained as an A/B performance claim. A future isolated mux comparison must run
both revisions through the validated color contract.

## 2026-07-29 - PyTorch to direct CUDA runtime

The production frame path moved from PyTorch tensors to direct CUDA Python,
CV-CUDA, and TensorRT bindings. A controlled A/B benchmark compared adjacent
clean revisions:

- PyTorch: `bb226ec23f0a3035e2a583b6664f3d131e262fb1`.
- Direct CUDA: `6fd22b536165a650832b6c0af8657fc4fbf0801f`.
- Workload: canonical SPAN `720p -> 1440p`.
- Pipeline: NVDEC -> CV-CUDA -> TensorRT -> CV-CUDA -> NVENC.
- GPU: RTX 3090 at a 350 W board limit.
- Workload size: 100 warmup frames and 1000 measured frames.
- Runs: three alternating runs per revision; all output validation passed.
- Engine SHA256:
  `d147623c0c5cbf41f303444a71e9c0cadbd2560511d48a16a83b8ce7dc724f29`.
- Input SHA256:
  `7bbef1c5d80ce5452f2b5b61d04a1b94458d044176ab3a2da19984d4a8180062`.

| Metric | PyTorch | Direct CUDA | Change |
|---|---:|---:|---:|
| Median end-to-end throughput | 49.717 FPS | 55.283 FPS | +11.2% |
| Median startup | 2.593 s | 0.816 s | -68.5% |
| Median steady-state frame loop | 16.617 s | 16.483 s | -0.8% |
| Median finalize | 0.900 s | 0.757 s | -15.9% |
| Median CPU use | 0.597 cores | 0.539 cores | -9.8% |
| Median GPU utilization | 82.49% | 90.76% | +8.27 pp |
| Median power | 295.98 W | 313.31 W | +5.9% |
| Median energy per frame | 5.954 J | 5.669 J | -4.8% |

Most of the end-to-end gain comes from removing PyTorch process startup.
Steady-state frame-loop time also improved by 0.8%, so the migration introduced
no measured throughput regression. Higher GPU utilization increased average
power while reducing energy per processed frame.

A later standalone run on the direct-CUDA code measured 55.412 FPS with 0.212%
relative spread, within 0.3% of the controlled result. Its lifecycle data
measured 5 ms for NVENC drain, 113 ms for bitstream close, and 400 ms for the
then-current preserved-media mux. The controlled adjacent-revision comparison
remains the performance evidence.

## Retired Experiments

These measurements informed development but no longer describe the public
runtime or current benchmark contract. Keeping their conclusions here avoids
repeating dead-end experiments without presenting obsolete commands as usable
instructions.

| Date | Experiment | Recorded conclusion | Why detail was retired |
|---|---|---|---|
| 2026-07-27 | Pre-rewrite RTX 3090 comparison | Mixed parity and one SPAN 720p loss | Snapshot was withdrawn and preceded the corrected color path; replaced by current Madrid publications |
| 2026-07-12 | NVENC stream synchronization | Removed host busy-wait with no stable throughput change | Measured the PyTorch runtime with non-current CPU accounting |
| 2026-07-12 | TensorRT 26.04 -> 26.06 | No stable regression; CUDA Graph had no consistent gain | Old Quadro engines and superseded TensorRT/runtime contract |
| 2026-05-12 | TensorRT 26.03 -> 26.04 | No improvement; 1080p regressed in that stack | Measured with the Quadro engines and FP16 I/O implementation of that release |
| 2026-05-11 | NVDEC/NVENC buffer pool | Preallocation improved processing FPS by 2.6% | Design survives, but the profiler and runtime used for the number do not |
| 2026-05-11 | FP16 I/O | Improved throughput by 4.1% and reduced measured memory by 41.7% | Not a measurement of the current runtime: it [supports FP16 or FP32 at each binding](MODEL_CONTRACT.md#runtime-contract); the Madrid benchmarks use FP32 bindings around a mixed-FP16 graph |
| 2026-05-11 | CUDA Graph | No end-to-end gain beyond noise | Product option and legacy runtime were removed |
| 2026-05-11 | Docker dependency cache | Warm code-only rebuild reused dependency layers | No comparable timing was recorded; this is build behavior, not performance evidence |
