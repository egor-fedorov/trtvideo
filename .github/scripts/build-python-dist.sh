#!/usr/bin/env bash
# Test the exact release artifacts outside the checkout, without optional extras.
set -euo pipefail
out=$(realpath -m "${1:?output directory required}")
root=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$root"
mkdir -p "$out"
test -z "$(ls -A "$out")" || { echo "Distribution directory must be empty" >&2; exit 2; }
uv build --no-sources --out-dir "$out"
rm -f -- "$out/.gitignore" # uv adds this marker; it is not a release artifact.
uv run --no-project --with packaging .github/scripts/verify-python-dist.py "$out"
cd "$work"
unset PYTHONPATH TRTVIDEO_IMAGE_VARIANT

check_artifact() (
    local name=$1 site command kernel
    shift
    mkdir "$name"
    cd "$name"
    uv venv --python 3.12 venv
    uv pip install --python venv/bin/python --no-deps "$@"
    uv pip check --python venv/bin/python
    site=$(venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    cmp "$root/LICENSE" "$site"/trtvideo-*.dist-info/licenses/LICENSE
    for kernel in p010.cu sdr_bt709.cu; do
        cmp "$root/src/trtvideo/video/nvcodec/$kernel" "$site/trtvideo/video/nvcodec/$kernel"
    done
    venv/bin/trtvideo --help >/dev/null
    local version
    version=$(venv/bin/python -c 'from importlib.metadata import version; print(version("trtvideo"))')
    test "$(venv/bin/trtvideo --version)" = "trtvideo $version"
    venv/bin/build-engine --help >/dev/null
    venv/bin/export-onnx --help >/dev/null
    for command in compatibility-check compatibility-report prepare-compatibility-input; do
        venv/bin/trtvideo "$command" --help >/dev/null
    done
    # Native installs expose the commands, not image provenance for public evidence.
    local status=0
    venv/bin/trtvideo compatibility-check --onnx missing.onnx --model-name test \
        --model-source https://example.org/model --model-license MIT --output-dir report \
        --dry-run 2>error || status=$?
    test "$status" = 2
    grep -Fq 'published trtvideo image' error
    test ! -e report
    status=0
    venv/bin/export-onnx --output_dir exported 2>error || status=$?
    test "$status" = 2
    grep -Fq 'trtvideo[export]' error
    test ! -e exported
    if venv/bin/trtvideo demo 2>error; then
        echo "$name base install unexpectedly ran the demo" >&2; exit 1
    fi
    grep -Fq 'trtvideo[demo]' error
    test ! -e .demo
)

check_artifact wheel --no-index "$out"/*.whl
# The source install needs an isolated build backend, not runtime dependencies.
check_artifact sdist --no-cache "$out"/*.tar.gz

# These targets can install the base CLI but neither native runtime extra.
wheels=("$out"/*.whl)
for platform in x86_64-pc-windows-msvc aarch64-unknown-linux-gnu; do
    uv pip install --no-config --python wheel/venv/bin/python --python-platform "$platform" \
        --dry-run --no-index --no-cache "${wheels[0]}[gpu,demo]"
done
