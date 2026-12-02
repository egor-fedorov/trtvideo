# Licensing And Redistribution Audit

This document records the public distribution boundary and release inventory
reviewed on 2026-09-03. It is a technical record, not legal advice. The evidence
must be reviewed again when the TensorRT base, Ubuntu release, direct
dependencies, model assets, or benchmark media change.

## Distribution Boundary

| Material | Distributed by this project? | Governing terms |
|---|---|---|
| `trtvideo` source and documentation | Yes | Apache-2.0 |
| Python wheel and sdist | Yes, for stable releases | Apache-2.0; project source, license and packaging metadata only |
| Production container | Yes, for versioned releases | Mixed; see `THIRD_PARTY_NOTICES.md` and the release SBOM |
| `model-tools` container | Yes, for versioned releases | Mixed; see `THIRD_PARTY_NOTICES.md` and its release SBOM |
| Benchmark containers | No | Local/internal targets only |
| Model weights, ONNX, TensorRT engines | No | Upstream model terms |
| Input media and raw benchmark artifacts | No | Upstream media terms |
| Compact benchmark JSON and generated SVGs | Yes | Repository Apache-2.0; underlying measurements retain recorded provenance |

The production image is intentionally narrower than the local toolchain. It
contains `trtvideo`, `build-engine`, TensorRT, CUDA Python bindings, CV-CUDA,
PyNvVideoCodec, ONNX, and FFmpeg. The separately published `model-tools` image
also contains CPU-only PyTorch, torchvision, Spandrel, ONNX Script, ONNX
Runtime, and ONNX conversion tools. Benchmark-only diagnostics remain confined
to non-published targets.

The native Python distributions do not bundle CUDA, TensorRT, FFmpeg, PyTorch,
models or media. Selecting an extra instructs the installer to fetch upstream
dependencies separately; each dependency retains its own license.

The November 2026 source update uses the same NVIDIA TensorRT container
family (26.11, Ubuntu 24.04), the CUDA 13 build of CV-CUDA, and CPU wheels
for model export. The updated direct package declarations are recorded in
[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md). Review the new base
notices and both image SBOMs for the next release; prior attestations describe
only the images to which they are attached.

## NVIDIA Components And Benchmark Publication

The Dockerfile pins the TensorRT NGC base by digest. The base-provided NVIDIA
notices are preserved in every derived target. At audit time, NVIDIA's AI
Product Terms classify publicly available no-cost NGC software as Community
Products and expressly permit distribution as part of a customer product,
subject to their distribution requirements. Proprietary SDK components such as
CUDA and TensorRT remain restricted to NVIDIA platforms. Consumers must review
and accept the current:

- [NVIDIA Software License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/);
- [Product Specific Terms for NVIDIA AI Products](https://www.nvidia.com/en-us/agreements/enterprise-software/product-specific-terms-for-ai-products/).

The NVIDIA agreement normally restricts publication of benchmark and
performance data. NVIDIA's published
[container benchmarking policy](https://docs.nvidia.com/nvidia-containers-benchmarking.pdf)
lists `nvcr.io/nvidia/tensorrt:*` among the containers whose benchmark,
regression, and performance data may be published without separate permission.
The repository's TensorRT measurements therefore remain tied to that named
container family and exact image provenance.

## Model And Media Assets

The tools download these assets only into ignored local directories:

| Asset | Use | Recorded license | Redistribution policy |
|---|---|---|---|
| RealESRGAN_x2plus v0.2.1 weights | Demo and benchmark | BSD-3-Clause project license | Download from the pinned upstream release; do not add to an image or git |
| 2xLiveActionV1_SPAN weights | Benchmark only | CC-BY-NC-SA-4.0 | Non-commercial benchmark asset; download locally and never publish with the image |
| Madrid-2021-05-06 source | Benchmark input | CC0-1.0 | Download locally; prepared clips and raw media remain excluded |
| Jacqueville beach in may 2026 (0) by Poro26 | Demo and compatibility input | CC-BY-SA-4.0 | Download locally; generated excerpts and enhanced outputs remain CC BY-SA 4.0 adaptations with attribution and modifications recorded in manifests and MP4 metadata |

The workload manifests and `src/trtvideo/demo/config.py` are the
machine-readable sources of truth for URLs, hashes, sizes, license references,
and attribution. Generated ONNX and TensorRT engines are also excluded because
they derive from the selected weights and are GPU/TensorRT specific.

The Jacqueville media license applies to the downloaded source and generated
demo media, not to the Apache-2.0 project code. Redistribution of a generated
demo video must retain attribution, the CC BY-SA 4.0 license link, and the
record of modifications embedded by the workflow.

## Published Image Contract

Every versioned production and model-tools image is built from a clean release
tag. Both exclude repository-local models, media, demo files, and benchmark
artifacts; production additionally excludes PyTorch and model-conversion
tooling. Their TensorRT base is selected by immutable digest, and the
base-provided NVIDIA plus Ubuntu package notices remain intact.

Each registry manifest carries an SBOM and build provenance. Separate signed
GitHub attestations bind both image digests to the release revision, and both
immutable digests are recorded with the GitHub release. Publication requires
`GHCR_REDISTRIBUTION_APPROVED=true` and
`GHCR_MODEL_TOOLS_REDISTRIBUTION_APPROVED=true` in the protected
`ghcr-release` environment. Both GHCR packages must be public so the release
job's unauthenticated pull check passes. The release evidence must identify the
exact FFmpeg, x264 and x265 runtime package versions and corresponding Ubuntu
source packages. Each release image has its own package inventory; the model-tools
record does not assume the production versions.
`make check` remains required. Both signed candidate digests must pass
[release acceptance](TESTING.md#release-acceptance) before the workflow applies
user-facing image tags.

No automated check can establish that a use or redistribution is legally
permitted. Automation records composition and provenance so that a legal
decision can be made against concrete evidence rather than an assumed
dependency list.
