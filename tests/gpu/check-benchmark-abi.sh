#!/usr/bin/env bash
# Qualify the project runtime on the pinned benchmark base, not its performance.
set -euo pipefail
cd "$(dirname "$0")/../.."
base=$(<benchmarks/docker/base-image.txt)
iid=$(mktemp)
trap 'rm -f "$iid"' EXIT
docker build --network "${BENCHMARK_BUILD_NETWORK:-default}" \
    --target benchmark --build-arg "BASE_IMAGE=$base" \
    --build-arg IMAGE_REFERENCE=trtvideo:benchmark-abi-check \
    --iidfile "$iid" -t trtvideo:benchmark-abi-check .
image=$(<"$iid")
printf 'Benchmark base: %s\nBuilt image: %s\n' "$base" "$image"

# Mount only the tests: imports and the lock must come from the rebuilt image.
docker run --rm --pull=never --gpus device=0 --network none \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD/tests/gpu:/checks:ro" \
    -w /checks -i "$image" bash -se -- "$(sha256sum uv.lock | cut -d' ' -f1)" <<'CHECK'
set -euo pipefail
printf '%s  /app/uv.lock\n' "$1" | sha256sum --check
python3 - <<'PY'
import importlib.metadata
import tomllib
from pathlib import Path

lock = tomllib.loads(Path("/app/uv.lock").read_text())
locked = {p["version"] for p in lock["package"] if p["name"] == "cuda-bindings"}
installed = importlib.metadata.version("cuda-bindings")
if locked != {installed}:
    raise SystemExit(f"cuda-bindings: installed {installed}, locked {sorted(locked)}")
print(f"cuda-bindings: {installed}")
PY
trtvideo doctor --gpu-id 0 --disk-path /tmp
python3 -B -m unittest -v check_sdr_color.SdrColorTest.test_full_range_h264_round_trip \
    check_sdr_color.SdrColorTest.test_limited_bt709_fp32_round_trip
CHECK
