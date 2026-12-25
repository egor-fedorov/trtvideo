"""Reject unexpected release files and anything except our source and packaging metadata."""

import sys
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

from packaging.requirements import Requirement


def check_metadata(raw: bytes, readme: bytes) -> None:
    headers = BytesParser().parsebytes(raw)
    if headers.get("Description-Content-Type") != "text/markdown" or (
        not readme.strip() or headers.get_payload(decode=True).strip() != readme.strip()
    ):
        raise ValueError("expected PYPI_README.md as the distribution description")
    if set(headers.get_all("Provides-Extra", [])) != {"gpu", "export", "demo"}:
        raise ValueError("expected only the public gpu, export and demo extras")
    target = {"sys_platform": "linux", "platform_machine": "x86_64", "extra": "export"}
    requirements = [Requirement(r) for r in headers.get_all("Requires-Dist", [])]
    for package in ("torch", "torchvision"):
        specs = [
            spec
            for req in requirements
            if req.name == package and (req.marker is None or req.marker.evaluate(target))
            for spec in req.specifier
        ]
        if not any(spec.operator == "==" and spec.version.endswith("+cpu") for spec in specs):
            raise ValueError(f"Linux x86_64 export must require a CPU build of {package}")
    if headers.get("License-Expression") != "Apache-2.0" or headers.get_all("License-File") != [
        "LICENSE"
    ]:
        raise ValueError("expected Apache-2.0 License-Expression and LICENSE in package metadata")


def verify(directory: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    readme = (root / "PYPI_README.md").read_bytes()
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    package = f"trtvideo-{version}"
    wheel = directory / f"{package}-py3-none-any.whl"
    sdist = directory / f"{package}.tar.gz"
    if set(directory.iterdir()) != {wheel, sdist}:
        raise ValueError(f"expected only {wheel.name} and {sdist.name}")
    sources = {
        path.relative_to(root / "src").as_posix() for path in (root / "src/trtvideo").rglob("*.py")
    }
    # NVRTC compiles these sources at runtime; require both without allowing arbitrary .cu files.
    sources.update({"trtvideo/video/nvcodec/p010.cu", "trtvideo/video/nvcodec/sdr_bt709.cu"})
    with zipfile.ZipFile(wheel) as archive:
        names = {info.filename for info in archive.infolist() if not info.is_dir()}
        metadata = f"{package}.dist-info/"
        check_metadata(archive.read(metadata + "METADATA"), readme)
        required = sources | {
            metadata + name
            for name in ("METADATA", "WHEEL", "RECORD", "licenses/LICENSE", "entry_points.txt")
        }
        unexpected = names - required - {metadata + "top_level.txt"}
        if unexpected or required - names:
            raise ValueError(
                f"invalid wheel contents: extra={unexpected}, missing={required - names}"
            )
    with tarfile.open(sdist) as archive:
        files = set()
        for info in archive:
            path = PurePosixPath(info.name).relative_to(package)
            if ".." in path.parts or not (info.isdir() or info.isfile()):
                raise ValueError(f"unsafe sdist entry: {info.name}")
            if not info.isdir():
                files.add(str(path))
        pkg_info = archive.extractfile(f"{package}/PKG-INFO")
        if pkg_info is None:
            raise ValueError("missing sdist metadata")
        check_metadata(pkg_info.read(), readme)
        expected = {"src/" + file for file in sources}
        expected.update({"LICENSE", "README.md", "PYPI_README.md", "PKG-INFO", "pyproject.toml"})
        allowed = expected | {"setup.cfg"}
        allowed.update(
            "src/trtvideo.egg-info/" + name
            for name in (
                "PKG-INFO",
                "SOURCES.txt",
                "dependency_links.txt",
                "entry_points.txt",
                "requires.txt",
                "top_level.txt",
            )
        )
        if files - allowed or expected - files:
            raise ValueError(
                f"invalid sdist contents: extra={files - allowed}, missing={expected - files}"
            )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
