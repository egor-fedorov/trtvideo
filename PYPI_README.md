# trtvideo

Upscale video with a TensorRT model from the command line. Decoded frames
stay on the NVIDIA GPU from NVDEC through inference to NVENC. FFmpeg muxes
the result with the original non-video streams.

Prefer Docker? The [Docker quick start](https://github.com/egor-fedorov/trtvideo/blob/v0.8.0/README.md#quick-start)
needs neither a Python environment nor a source checkout.

## Native installation

Use **Linux x86_64, Python 3.12** and an NVIDIA driver with NVDEC and NVENC.
Install FFmpeg with `ffprobe` and `libx264` (also `libx265` for HEVC output).
Allow several GB for TensorRT, the environment and the download cache.
The base package alone provides the CLI, not the GPU runtime.

In an empty directory, use [uv](https://docs.astral.sh/uv/getting-started/installation/)
to install the runtime and check your host:

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python 'trtvideo[gpu]'
.venv/bin/trtvideo doctor
```

## Try it without a model

Add the demo to the same environment. It uses CPU PyTorch for model export;
video processing still runs on the GPU. The CPU wheel index is required
for both `[demo]` and `[export]`, not for `[gpu]`.

```bash
uv pip install --python .venv/bin/python --torch-backend cpu 'trtvideo[demo]'
.venv/bin/trtvideo demo --root .demo-native
```

The first run downloads the sample video and RealESRGAN weights and builds
an engine for your GPU. Open `.demo-native/output/demo_1440p.mp4` to see the
five-second result. The next run reuses the verified downloads and engine.

## Process your own video

With `[gpu]` and a compatible static ONNX model, build an engine for your
input resolution and try a short clip first:

```bash
.venv/bin/trtvideo build-engine model.onnx --output model.engine
.venv/bin/trtvideo --engine model.engine --input input.mp4 --output sample.mp4 --max-frames 30
```

Rebuild engines and timing caches when switching GPUs or TensorRT builds.
Keep native and Docker caches separate. See the
[model contract](https://github.com/egor-fedorov/trtvideo/blob/v0.8.0/docs/MODEL_CONTRACT.md),
[media requirements](https://github.com/egor-fedorov/trtvideo/blob/v0.8.0/README.md#media-contract)
and [native installation guide](https://github.com/egor-fedorov/trtvideo/blob/v0.8.0/docs/TESTING.md#native-package)
for supported inputs, pip instructions and release constraints.
