import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from trtvideo.artifacts import write_atomic_text
from trtvideo.models.export_conformance import write_conformance_report
from trtvideo.pipelines.reporting import ProcessReportingError, write_json_document


def test_concurrent_conformance_writers_publish_complete_documents(tmp_path, monkeypatch):
    dest = tmp_path / "report.json"
    dest.write_text("{}")
    dest.chmod(0o640)
    write = Path.write_text
    ready = Barrier(2, timeout=5)

    def synchronized_write(path, *args, **kwargs):
        size = write(path, *args, **kwargs)
        ready.wait()  # Both writes finish before either publisher renames its file.
        return size

    monkeypatch.setattr(Path, "write_text", synchronized_write)
    reports = [{"writer": 1}, {"writer": 2}]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda report: write_conformance_report(dest, report), reports))
    assert json.loads(dest.read_text()) in reports
    assert dest.stat().st_mode & 0o777 == 0o640
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize("existing", [False, True])
def test_interrupted_result_write_does_not_publish_partial_document(
    tmp_path, monkeypatch, existing
):
    dest = tmp_path / "result.json"
    if existing:
        dest.write_text("previous")
    write = Path.write_text

    def interrupted_write(path, *args, **kwargs):
        write(path, "{")
        raise OSError("out of space")

    monkeypatch.setattr(Path, "write_text", interrupted_write)
    with pytest.raises(ProcessReportingError, match="Cannot write result JSON"):
        write_json_document(dest, {"status": "completed"})
    assert list(tmp_path.iterdir()) == ([dest] if existing else [])
    if existing:
        assert dest.read_text() == "previous"


def test_atomic_writer_does_not_replace_a_symlink(tmp_path):
    dest = tmp_path / "report.json"
    original = tmp_path / "original.json"
    original.write_text("original")
    dest.symlink_to(original)
    with pytest.raises(OSError, match="regular file"):
        write_atomic_text(dest, "new")
    assert dest.is_symlink() and original.read_text() == "original"
