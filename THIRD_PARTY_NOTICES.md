# Third-Party Notices

This notice describes the principal third-party components in the `trtvideo`
container targets. It is an inventory, not a replacement for the license text
shipped with each component and not legal advice.

The `trtvideo` source and documentation are Apache-2.0. The complete image has
no single project-wide SPDX license because the base image, operating-system
packages, and Python packages retain their own terms. Model weights and media
are not included.

## Production Image

### NVIDIA TensorRT Base

The production target derives from the immutable TensorRT base image recorded
in `Dockerfile`. TensorRT, CUDA, `cuda-bindings`, and other NVIDIA components
retain their NVIDIA or component-specific terms. The base image states that it
is governed by the:

- [NVIDIA Software License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/);
- [Product Specific Terms for NVIDIA AI Products](https://www.nvidia.com/en-us/agreements/enterprise-software/product-specific-terms-for-ai-products/).

The original NVIDIA notices and TensorRT OSS notices remain in the image under
`/opt/nvidia/`, `/workspace/license.txt`, and `/workspace/tensorrt/oss/`.
NVIDIA's proprietary SDK components are licensed only for systems with NVIDIA
platforms. Users and redistributors are responsible for complying with the
applicable NVIDIA terms.

### Ubuntu And FFmpeg

The base is Ubuntu 24.04 and the image installs the Ubuntu `ffmpeg` package.
Ubuntu's default FFmpeg binaries include GPL components; the package copyright
record describes the resulting command-line binaries as GPL-2.0-or-later and
some library variants as effectively GPL-3.0-or-later. The dependency closure
also contains the `libx264` and `libx265` runtime libraries. Both list
GPL-2.0-or-later in their Ubuntu package copyright records. Their inclusion
in the image does not change the default trtvideo encoder, NVIDIA NVENC.

Exact package versions are recorded in each release SBOM. Package copyright
and license texts remain under `/usr/share/doc/<package>/copyright` and
`/usr/share/common-licenses/`. Corresponding Ubuntu source packages are
available for [FFmpeg](https://packages.ubuntu.com/source/noble/ffmpeg),
[x264](https://packages.ubuntu.com/source/noble/x264) and
[x265](https://packages.ubuntu.com/source/noble/x265) from Ubuntu
and the [Ubuntu package snapshot service](https://snapshot.ubuntu.com/), keyed
by the versions in that SBOM.

FFmpeg and the Python application are separate programs communicating through
process and pipe interfaces. The GPL terms still apply to redistribution of the
FFmpeg, x264 and x265 binaries themselves.

### Direct Python Components

The production target installs these direct Python components in addition to
the packages already present in the TensorRT base:

| Component | License recorded by the package |
|---|---|
| CUDA Python bindings ([`cuda-bindings` 13.5.0](https://pypi.org/project/cuda-bindings/13.5.0/)) | Apache-2.0 (Python package, not the underlying CUDA libraries) |
| CV-CUDA ([`cvcuda-cu13` 0.19.0](https://pypi.org/project/cvcuda-cu13/0.19.0/)) | Apache-2.0 |
| PyNvVideoCodec | MIT |
| ONNX | Apache-2.0 |

Their complete package metadata and license files remain in the Python
installation. Transitive packages and exact versions are enumerated by the
release SBOM attached to the GHCR image manifest.

### uv

The `uv` and `uvx` binaries come from the digest-pinned Astral uv image.
The MIT notice from the corresponding uv release follows:

```text
MIT License

Copyright (c) 2025 Astral Software Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Published Model-Tools Image And Local Benchmark Target

The separately published `model-tools` image additionally installs CPU-only
PyTorch and torchvision (BSD-family), Spandrel (MIT), ONNX Runtime (MIT), ONNX
Script (MIT), and ONNX Converter Common (MIT). Their package metadata and
license files remain in the image and exact versions are recorded by its SBOM.
The local `benchmark` target additionally installs diagnostic packages and is
not published to GHCR.

## Assets Not Included

Model weights, exported ONNX files, TensorRT engines, input videos, benchmark
outputs, and raw benchmark artifacts are not included in the source repository
or published production/model-tools images. Their source, license, and
attribution records are documented in `docs/LICENSING.md` and the benchmark
workload manifests.
