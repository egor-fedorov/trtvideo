"""Host-side Docker boundary. No GPU dependencies are imported on the host."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

BASE = (Path(__file__).resolve().parents[2] / "docker/base-image.txt").read_text().strip()
IMAGES = {
    "trtvideo": "trtvideo:benchmark",
    "vstrt": "trtvideo:benchmark-vstrt",
    "tas": "trtvideo:benchmark-tas",
}
TIMING_CACHE = "models/cache/benchmark-trt11.2.1.2.cache"


def output(*argv: str, root: Path) -> str:
    return subprocess.check_output(argv, cwd=root, text=True).strip()


def execute(argv: Sequence[str], root: Path) -> int:
    print(f"  {shlex.join(argv)}", file=sys.stderr, flush=True)
    return subprocess.run(argv, cwd=root, check=False).returncode


def gpu_arguments(gpu_id: int) -> list[str]:
    """Expose exactly one host device; all container clients use ordinal zero."""
    if gpu_id < 0:
        raise ValueError("GPU id must be non-negative")
    return ["--gpus", f"device={gpu_id}", "-e", f"TRTVIDEO_BENCHMARK_HOST_GPU_ID={gpu_id}"]


def container(
    root: Path,
    image: str,
    argv: Sequence[str],
    *,
    mounts: Sequence[str],
    read_only_files: Sequence[str] = (),
    gpu_id: int | None = None,
    offline: bool = False,
    identity: bool = False,
    timeout: bool = False,
    env: Sequence[str] = (),
) -> int:
    cmd = ["docker", "run", "--rm"]
    if offline:
        cmd += ["--network", "none"]
    if gpu_id is not None:
        cmd += gpu_arguments(gpu_id)
    cmd += ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
    if timeout:
        cmd += ["-e", "TRTVIDEO_BENCHMARK_TIMEOUT_SECONDS"]
    if identity:
        image_id = output("docker", "image", "inspect", "--format", "{{.Id}}", image, root=root)
        cmd += ["-e", f"TRTVIDEO_IMAGE_REF={image}", "-e", f"TRTVIDEO_IMAGE_ID={image_id}"]
    for value in env:
        cmd += ["-e", value]
    for name in read_only_files:
        source = root / name
        if not source.is_file():
            raise ValueError(f"Missing read-only file: {source}")
        cmd += ["-v", f"{source}:/app/{name}:ro"]
    for mount in mounts:
        name, _, mode = mount.partition(":")
        source = root / name
        if not source.is_dir():
            if mode == "ro":
                raise ValueError(f"Missing read-only mount: {source}")
            source.mkdir(parents=True, exist_ok=True)
        dest = Path("/app") / name
        cmd += ["-v", f"{source}:{dest}" + (f":{mode}" if mode else "")]
    return execute([*cmd, image, *argv], root)


def build(root: Path, participant: str) -> int:
    args = ["docker", "build", "--build-arg", f"IMAGE_REFERENCE={IMAGES[participant]}"]
    if participant != "vstrt":
        revision = output("git", "rev-parse", "HEAD", root=root)
        dirty = bool(output("git", "status", "--porcelain", root=root))
        args += ["--build-arg", f"VCS_REF={revision}", "--build-arg", f"VCS_DIRTY={int(dirty)}"]
    if participant == "trtvideo":
        version = re.search(r'^version = "([^"]+)"$', (root / "pyproject.toml").read_text(), re.M)
        if version is None:
            raise ValueError("Missing project version")
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: UP017
        args += [
            "--build-arg",
            f"BASE_IMAGE={BASE}",
            "--build-arg",
            f"VERSION={version[1]}",
            "--build-arg",
            f"BUILD_DATE={stamp}",
            "--target",
            "benchmark",
        ]
    else:
        args += ["-f", f"benchmarks/docker/{participant}.Dockerfile"]
        if participant == "vstrt":
            args += [
                "--build-arg",
                f"BASE_IMAGE={IMAGES['trtvideo']}",
                "--build-arg",
                f"PLUGIN_BASE_IMAGE={BASE}",
            ]
    return subprocess.run(
        [*args, "-t", IMAGES[participant], "."],
        cwd=root,
        env={**os.environ, "DOCKER_BUILDKIT": "1"},
        check=False,
    ).returncode
