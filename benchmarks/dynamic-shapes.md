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
