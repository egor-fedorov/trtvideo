# syntax=docker/dockerfile:1.7

ARG BASE_IMAGE=nvcr.io/nvidia/tensorrt:26.11-py3@sha256:115a1b4a7c77fb72c019e57518601a047192b50d683bafb7cd16b38258d81039
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f
FROM ${UV_IMAGE} AS uv
FROM ${BASE_IMAGE} AS runtime-deps

ARG BASE_IMAGE

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    UV_LINK_MODE=copy \
    UV_NO_MANAGED_PYTHON=1 \
    VIRTUAL_ENV=/opt/trtvideo \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
WORKDIR /app

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends ffmpeg

COPY --from=uv /uv /uvx /usr/local/bin/

ARG INSTALL_DEV=0
COPY pyproject.toml uv.lock ./
# Use a dedicated venv because the base image's /usr Python is externally managed.
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv venv "${VIRTUAL_ENV}" --system-site-packages && \
    if [ "$INSTALL_DEV" = "1" ]; then \
        uv export --frozen --no-emit-project --group docker --group dev \
            --output-file /tmp/requirements.txt; \
    else \
        uv export --frozen --no-emit-project --no-dev --group docker \
            --output-file /tmp/requirements.txt; \
    fi && \
    uv pip install --python "${VIRTUAL_ENV}" -r /tmp/requirements.txt && \
    rm /tmp/requirements.txt

ENV TRTVIDEO_BASE_IMAGE="${BASE_IMAGE}"
LABEL org.opencontainers.image.description="GPU-resident TensorRT video processing" \
      org.opencontainers.image.documentation="https://github.com/egor-fedorov/trtvideo#readme" \
      org.opencontainers.image.source="https://github.com/egor-fedorov/trtvideo" \
      org.opencontainers.image.title="trtvideo" \
      org.opencontainers.image.url="https://github.com/egor-fedorov/trtvideo"

ENTRYPOINT []

FROM runtime-deps AS model-tools-deps
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv sync --frozen --no-dev --active --inexact --no-install-project \
        --group docker --extra export

FROM model-tools-deps AS benchmark-deps
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv sync --frozen --no-dev --active --inexact --no-install-project \
        --group docker --extra export --group benchmark

# Install just the project into a relocatable filesystem overlay, not another venv.
FROM runtime-deps AS project
COPY README.md PYPI_README.md LICENSE ./
COPY src/ src/
COPY LICENSE THIRD_PARTY_NOTICES.md /project/usr/share/doc/trtvideo/
COPY docs/LICENSING.md /project/usr/share/doc/trtvideo/LICENSING.md
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv pip install --python "${VIRTUAL_ENV}" --prefix "/project${VIRTUAL_ENV}" --no-deps . && \
    mkdir -p /project/app && mv README.md LICENSE src /project/app/

FROM benchmark-deps AS benchmark
COPY --from=project /project/ /
COPY benchmarks/ benchmarks/
COPY stubs/ stubs/
COPY --chmod=755 benchmarks/bin/benchmark-trtvideo /usr/local/bin/benchmark-trtvideo
ARG BUILD_DATE=unknown
ARG VERSION=dev
ARG VCS_REF=unknown
ARG VCS_DIRTY=unknown
ARG IMAGE_REFERENCE=trtvideo:benchmark
ENV TRTVIDEO_BUILD_REVISION="${VCS_REF}" TRTVIDEO_BUILD_DIRTY="${VCS_DIRTY}" \
    TRTVIDEO_IMAGE_REF="${IMAGE_REFERENCE}" TRTVIDEO_IMAGE_VARIANT=benchmark
LABEL org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}"

FROM model-tools-deps AS model-tools
COPY --from=project /project/ /
ARG BUILD_DATE=unknown
ARG VERSION=dev
ARG VCS_REF=unknown
ARG VCS_DIRTY=unknown
ARG IMAGE_REFERENCE=trtvideo:model-tools
ENV TRTVIDEO_BUILD_REVISION="${VCS_REF}" TRTVIDEO_BUILD_DIRTY="${VCS_DIRTY}" \
    TRTVIDEO_IMAGE_REF="${IMAGE_REFERENCE}" TRTVIDEO_IMAGE_VARIANT=model-tools
LABEL org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}"

FROM runtime-deps AS production
COPY --from=project /project/ /
# PyTorch model export and ONNX rewriting are confined to model-tools.
RUN rm -f "${VIRTUAL_ENV}/bin/export-onnx" "${VIRTUAL_ENV}/bin/prepare-onnx"
ARG BUILD_DATE=unknown
ARG VERSION=dev
ARG VCS_REF=unknown
ARG VCS_DIRTY=unknown
ARG IMAGE_REFERENCE=trtvideo:latest
ENV TRTVIDEO_BUILD_REVISION="${VCS_REF}" TRTVIDEO_BUILD_DIRTY="${VCS_DIRTY}" \
    TRTVIDEO_IMAGE_REF="${IMAGE_REFERENCE}" TRTVIDEO_IMAGE_VARIANT=production
LABEL org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}"
