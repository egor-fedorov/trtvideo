# One SPAN engine for two video sizes

[Issue #13](https://github.com/egor-fedorov/trtvideo/issues/13) asks whether a
batch worker receiving both 1280x720 and 1920x1080 videos can deploy **one**
TensorRT plan per model/GPU instead of two without paying for the larger
resolution on every job. Each video is a separate process with one fixed
resolution. This is not support for arbitrary sizes, resolution changes within
a video, portable engine binaries, or a new public CLI flag.

## Reproduce

Use a local Linux NVIDIA GPU and the two prepared Madrid clips and pinned SPAN
checkpoint from the benchmark asset workflow. Run from the checkout:

```sh
make build-typecheck-runtime
make -C benchmarks investigate-dynamic-shapes
```

The image contains the production TensorRT runtime and CPU model export tools.
Only GPU 0 is exposed. The offline, unprivileged container shares the host PID
namespace so NVML can attribute memory to the measured worker rather than the
whole desktop. Code, weights and clips are read-only. A new directory is printed
on each invocation; the default parent is
`artefacts/benchmarks/experiments/dynamic-shapes/`. Allow several GB for raw
captures and compressed video. Use `DYNAMIC_ASSET_ROOT=/path/to/checkout` for
assets in a separate checkout, or `DYNAMIC_OUTPUT_ROOT=/path/to/results`.
No data from this target enter canonical tuned campaigns or published figures.

## Controls

All plans parse **identical** mixed-FP16 ONNX bytes, with FP32 RGB boundaries.
The checkpoint is exported with genuinely symbolic spatial dimensions and the
FP32 graph is checked against PyTorch on two sizes. Builders run in separate
processes with optimization level 5, an 8 GiB workspace limit and empty timing
caches. Compare build seconds and serialized bytes for the **sum** of the two
static plans with each single dynamic plan:

| Mode | Plans | TensorRT input |
| --- | ---: | --- |
| A | 2 | Parsed network input specialized to each static shape before building |
| B | 1 | Two distinct profiles, each with min = opt = max |
| C | 1 | One profile: min = opt = 720p, max = 1080p |

The experimental sidecar binds the engine and ONNX SHA-256, input/output names,
FP32 dtype, scale (2), even alignment, exact NCHW allowlist and profile bounds.
After probing the clip, the worker rejects unlisted dimensions, checks the
actual plan, selects the profile on the inference CUDA stream, resolves output
shape, verifies strides and binds CV-CUDA buffers once. It requests TensorRT
context memory on profile change, not for all profiles at once. The negative
controls exercise below-minimum, above-maximum, wrong aspect, 1600x900 inside
the ranged profile, a stale sidecar, and the production CLI's static contract.
All rejected jobs must preserve a pre-existing destination.

## Reading Results

1. An 8-frame smoke and a separate 1000-frame capture use the normal video
   pipeline. FFmpeg validates the outputs. Frames 0, 499 and 999 must have
   byte-identical model inputs versus A and finite outputs meeting Madrid's
   tensor thresholds (RMSE <= 0.007843, p99 <= 0.015686, PSNR >= 42 dB).
   Decoded MP4 comparisons use all 1000 frames (PSNR >= 35 dB, SSIM >= 0.95).
2. Timing uses fresh, uninstrumented-for-quality workers and complete process
   wall time. Each measured 1000-frame run follows a separate 100-frame warmup
   and 10 seconds idle. Orders rotate ABC, BCA, CAB at each size. Startup is
   process launch to first completed frame; CPU is child CPU seconds per wall
   second; VRAM is peak sampled memory attributed to the worker PID at 100 ms.
3. Each candidate must reach >= 97% of static median FPS and <= 110% of static
   median PID VRAM at **both** sizes. If paired ratios straddle a boundary or
   FPS spread exceeds 5%, extend all modes equally from three rounds to five.
   Persistent ambiguity, thermal slowdown, or unavailable PID attribution is
   inconclusive. Desktop graphics activity is disclosed separately; such a run
   is diagnostic only, even when it clears the local thresholds.

`measurement/report.json` gives build totals, quality, medians and per-size
decisions. `quality/` contains tensor dumps, FFmpeg statistics and rejected-job
logs; `performance/` retains per-run media checks, NVML samples, worker memory
samples and lifecycle timing. An incomplete report is not a result. The
public runtime, compatibility matrix and static sidecar contract are unchanged.

## Local SPAN Pilot

Measured on 2026-11-29 at revision `c75b971`, on a display-attached RTX 4060 Ti
(16 GB, 165 W) with an i5-12400F, driver 620.73.04 and TensorRT 11.5.0.61.
All plans used mixed ONNX SHA-256
`baeff596b3688eb33119075c2ade0a1ee88d17ac7d1124d63dfd53cd103e6aba`.
This is a feasibility experiment, not a replacement for the published Madrid
results on dedicated GPUs.

| Layout | Files to deploy | Build seconds | Serialized bytes |
| --- | ---: | ---: | ---: |
| A: static pair | 2 | 188.8 (71.3 + 117.5) | 2,798,016 |
| B: two exact profiles | 1 | 155.1 | 1,564,996 |
| C: one ranged profile | 1 | 58.5 | 1,404,988 |

One cold-cache build per plan, excluding the common ONNX export. Both
multi-resolution plans handled both jobs without rebinding per frame. All
negative controls passed. The exact input tensors matched A on all sampled
frames. The table shows the worst raw tensor RMSE across those frames and the
decoded PSNR/SSIM across the full clip:

| Input | Layout | Max RMSE | MP4 PSNR (dB) | MP4 SSIM |
| --- | --- | ---: | ---: | ---: |
| 720p | B | 0.0001865 | 51.362 | 0.996135 |
| 720p | C | 0.0001865 | 51.362 | 0.996135 |
| 1080p | B | 0.0001864 | 52.331 | 0.996600 |
| 1080p | C | 0.0002867 | 52.323 | 0.996596 |

**Timing is diagnostic, not a pass.** The table shows medians of three rotated
1000-frame process runs per cell, including process startup and final mux.
All 18 outputs passed media validation. Each run had attributable worker VRAM
and no thermal slowdown, but other desktop processes already held compute
contexts at baseline. All 18 fail the dedicated-GPU policy; all four formal
candidate/size comparisons are **inconclusive**. Extra rounds cannot resolve
known background contention. See the
[per-round measurements, environment errors and hashes](experiments/issue-13-span-4060ti.json).

| Input | Layout | FPS | Startup (s) | CPU cores | Peak worker MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 720p | A | 31.680 | 0.880 | 1.089 | 1226 |
| 720p | B | 31.757 | 0.879 | 1.090 | 1204 |
| 720p | C | 31.540 | 0.871 | 1.088 | 2162 |
| 1080p | A | 14.284 | 0.885 | 1.098 | 2467 |
| 1080p | B | 14.389 | 0.951 | 1.103 | 2455 |
| 1080p | C | 14.251 | 0.949 | 1.094 | 2453 |

**Decision:** keep production static. B demonstrated the operational benefit:
one distributable plan for two known sizes, with both quality gates intact.
It is the candidate worth repeating against A on a dedicated GPU, for both
SPAN and RealESRGAN, before proposing public runtime or sidecar changes.
C used 936 MiB (+76.3%) more worker VRAM than A at 720p in this experiment,
well outside the 10% budget. This is total process memory, not a measurement
of one TensorRT allocation. Neither layout establishes a throughput advantage.
