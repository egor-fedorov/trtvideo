import hashlib
import io
import sqlite3
from pathlib import Path

import pytest

from benchmarks.scripts.report import publish_diagnostics
from benchmarks.scripts.report.publish_diagnostics import (
    CANONICAL_ROOT,
    DiagnosticPublicationError,
    EvidenceSource,
    _digest,
    _merge_intervals,
    _overlap_duration,
    analyze_nsight_sqlite,
)
from benchmarks.scripts.runtime.io import write_json


def _write_trace_database(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
            start INTEGER, end INTEGER, bytes INTEGER, copyKind INTEGER
        );
        CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id INTEGER PRIMARY KEY, name TEXT, label TEXT);
        CREATE TABLE ENUM_VIDEO_ENGINE_TYPE (id INTEGER PRIMARY KEY, name TEXT, label TEXT);
        CREATE TABLE GPU_VIDEO_ENGINE_WORKLOAD (
            start INTEGER, end INTEGER, engineType INTEGER
        );

        INSERT INTO StringIds VALUES (1, 'trtvideo.frame_loop');
        INSERT INTO NVTX_EVENTS VALUES (100, 1100, NULL, 1);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (100, 400), (300, 700), (900, 1100);
        INSERT INTO ENUM_VIDEO_ENGINE_TYPE VALUES (0, 'NVDEC', 'NV Decode');
        INSERT INTO ENUM_VIDEO_ENGINE_TYPE VALUES (1, 'NVENC', 'NV Encode');
        INSERT INTO GPU_VIDEO_ENGINE_WORKLOAD VALUES (150, 250, 0), (750, 1000, 1);
        INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (1, 'CUDA_MEMCPY_KIND_HTOD', 'H2D');
        INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (2, 'CUDA_MEMCPY_KIND_DTOH', 'D2H');
        INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (8, 'CUDA_MEMCPY_KIND_DTOD', 'D2D');
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (10, 20, 1024, 1);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (200, 250, 2048, 8);
        """
    )
    connection.commit()
    connection.close()


def test_interval_helpers_account_for_concurrent_work() -> None:
    assert _merge_intervals([(0, 5), (3, 8), (10, 12)]) == [(0, 8), (10, 12)]
    assert _overlap_duration([(0, 8), (10, 12)], [(4, 11)]) == 5


def test_digest_uses_bounded_reads_through_the_last_partial_chunk(monkeypatch):
    payload = b"raw trace record" * 200_000 + b"!"

    class BoundedReader(io.BytesIO):
        def read(self, size=-1):
            assert 0 < size < len(payload), "digest must not read the entire trace at once"
            return super().read(size)

    monkeypatch.setattr(Path, "open", lambda self, mode: BoundedReader(payload))
    assert _digest(Path("trace.nsys-rep")) == hashlib.sha256(payload).hexdigest()


def test_digest_preserves_empty_file_hash_and_reports_io_errors(tmp_path):
    path = tmp_path / "trace.sqlite"
    with pytest.raises(DiagnosticPublicationError, match="Cannot hash"):
        _digest(path)
    path.touch()
    assert _digest(path) == hashlib.sha256(b"").hexdigest()


def test_internal_artifact_alias_roundtrips_to_canonical_target(tmp_path):
    root = tmp_path / "copy"
    directory = root / "nsight"
    directory.mkdir(parents=True)
    target = directory / "trace.sqlite"
    target.touch()
    (root / "alias").symlink_to(directory, target_is_directory=True)
    source = EvidenceSource(root)
    assert source.resolve(CANONICAL_ROOT / "alias/trace.sqlite") == target
    assert source.canonical(target) == str(CANONICAL_ROOT / "nsight/trace.sqlite")


@pytest.mark.parametrize(
    "reference",
    ["/absolute", "another/archive/file", CANONICAL_ROOT, CANONICAL_ROOT / "nsight/../file"],
)
def test_reference_must_be_a_canonical_artifact_path(tmp_path, reference):
    with pytest.raises(DiagnosticPublicationError, match="path"):
        EvidenceSource(tmp_path).resolve(reference)


@pytest.mark.parametrize("entry", ["run.json", "subdir/run.json"])
def test_reference_must_remain_under_root_after_resolving_links(tmp_path, entry):
    root = tmp_path / "copy"
    root.mkdir()
    if "/" in entry:
        (root / "subdir").symlink_to(tmp_path, target_is_directory=True)
    else:
        (root / entry).symlink_to(tmp_path / entry)
    with pytest.raises(DiagnosticPublicationError, match="escapes diagnostics root"):
        EvidenceSource(root).resolve(CANONICAL_ROOT / entry)


@pytest.mark.parametrize("kind", ["trtexec", "nsight"])
def test_fixed_entry_is_checked_before_loading_json(tmp_path, monkeypatch, kind):
    root = tmp_path / "copy"
    root.mkdir()
    (root / kind).symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setattr(
        publish_diagnostics, "read_json_snapshot", lambda *a, **k: pytest.fail("unchecked read")
    )
    source = EvidenceSource(root)
    with pytest.raises(DiagnosticPublicationError, match="escapes diagnostics root"):
        if kind == "trtexec":
            publish_diagnostics._compact_trtexec(source, *publish_diagnostics.TRTEXEC_WORKLOADS[0])
        else:
            publish_diagnostics._compact_nsight(source, {}, "")


def test_analyze_nsight_sqlite_uses_frame_loop_intervals(tmp_path: Path) -> None:
    path = tmp_path / "trace #1 (50%?).sqlite"
    _write_trace_database(path)

    result = analyze_nsight_sqlite(path, frames=2)

    assert result["frame_loop_sec"] == pytest.approx(0.000001)
    assert result["cuda_kernel_time_coverage_of_frame_loop_percent"] == pytest.approx(80.0)
    assert result["nvdec_overlap_with_cuda_kernels_percent"] == pytest.approx(100.0)
    assert result["nvenc_overlap_with_cuda_kernels_percent"] == pytest.approx(40.0)
    assert result["startup_h2d_copy_count"] == 1
    assert result["frame_loop_h2d_copy_count"] == 0
    assert result["frame_loop_d2h_copy_count"] == 0
    assert result["frame_loop_d2d_copy_count"] == 1
    assert result["per_frame_d2d_mib"] == pytest.approx(1024 / 1024**2)
    assert result["per_frame_d2d_time_ms"] == pytest.approx(0.000025)
    assert result["material_per_frame_h2d_or_d2h"] is False


def test_analyze_nsight_sqlite_rejects_missing_tables(tmp_path: Path) -> None:
    path = tmp_path / "empty.sqlite"
    sqlite3.connect(path).close()

    with pytest.raises(DiagnosticPublicationError, match="lacks tables"):
        analyze_nsight_sqlite(path, frames=1)


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_unhashed_sqlite_sidecars_are_rejected_before_open(tmp_path, monkeypatch, suffix):
    path = tmp_path / "trace.sqlite"
    path.touch()
    (tmp_path / (path.name + suffix)).touch()
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: pytest.fail("unchecked open"))
    with pytest.raises(DiagnosticPublicationError, match="not standalone"):
        analyze_nsight_sqlite(path, frames=1)


@pytest.mark.parametrize("checks", [None, {}, [], {"frame_count": 1}, {"packets": False}])
def test_nsight_requires_nonempty_boolean_checks(tmp_path, checks):
    base, workload_id, variant = publish_diagnostics.NSIGHT_WORKLOAD
    manifest = {
        "document_type": "nsight-diagnostic",
        "scope": "diagnostic",
        "status": "valid",
        "publishable": False,
        "errors": [],
        "workload_id": workload_id,
        "variant": variant,
        "benchmark_contract_version": 2,
        "profile": {"returncode": 0, "output_validation": {"valid": True, "checks": checks}},
    }
    write_json(tmp_path / "nsight" / f"{base}-{variant}" / "manifest.json", manifest)
    with pytest.raises(DiagnosticPublicationError, match="Nsight output checks"):
        publish_diagnostics._compact_nsight(EvidenceSource(tmp_path), {}, "")
