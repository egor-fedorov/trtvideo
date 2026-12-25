import hashlib
import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from trtvideo.cli import export_onnx as cli
from trtvideo.models import export_conformance
from trtvideo.models.onnx_bundle import inspect_onnx_bundle


@pytest.fixture
def options(tmp_path, monkeypatch):
    source = tmp_path / "source.pth"
    source.write_bytes(b"checkpoint")
    monkeypatch.setattr(cli, "missing_export_modules", lambda: [])
    monkeypatch.setattr(cli, "load_model", lambda _: pytest.fail("must reject before loading"))
    return ["--model-path", str(source), "--output-dir", str(tmp_path / "out"), "--name", "sr"]


@pytest.mark.parametrize("name", ["", " ", ".", "..", "../sr", "/sr", "dir/sr", r"dir\sr", "C:sr"])
def test_export_requires_a_basename(options, tmp_path, name, capsys):
    with pytest.raises(SystemExit):
        cli.main([*options, "--name", name])
    assert "--name" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("conflict", ["source", "hardlink", "graph", "parent", "size"])
def test_export_rejects_collisions_before_touching_outputs(options, tmp_path, conflict, capsys):
    source = tmp_path / "source.pth"
    output = tmp_path / "out"
    alias = tmp_path / "alias"
    alias.hardlink_to(source)
    if conflict == "size":
        args = ["--size", "1280x720", "--size", "1280*720"]
    else:
        report = {
            "source": source,
            "hardlink": alias,
            "graph": output / "sr_720p.onnx",
            "parent": output,
        }[conflict]
        args = ["--conformance-report", str(report)]
    with pytest.raises(SystemExit):
        cli.main([*options, *args])
    assert "overlapping" in capsys.readouterr().err
    assert alias.samefile(source)
    assert source.read_bytes() == b"checkpoint"
    assert not output.exists()


@pytest.fixture
def exporter(options, monkeypatch, make_weighted_onnx):
    probe = Mock(shape=[1, 3, 16, 16])
    probe.detach().to().contiguous().numpy().tobytes.return_value = b"probe"
    monkeypatch.setattr(
        export_conformance, "EXPORT_PROBE_SHA256", hashlib.sha256(b"probe").hexdigest()
    )
    monkeypatch.setattr(export_conformance, "export_tool_versions", lambda: {})
    monkeypatch.setattr(cli, "load_model", lambda _: object())
    monkeypatch.setattr(
        cli,
        "run_export_conformance",
        lambda *_, quiet: {
            "scale": 1,
            "probe": probe,
            "output_shape": list(probe.shape),
            "metrics": {},
        },
    )

    def export(model, height, width, path, *, scale, quiet):
        make_weighted_onnx(Path(path), external=True)

    monkeypatch.setattr(cli, "export_onnx", export)
    return options


def test_export_publishes_all_sizes_and_shared_weights_before_report(exporter, tmp_path, capsys):
    output = tmp_path / "out"
    report = tmp_path / "reports" / "custom.json"
    args = [*exporter, "--conformance-report", str(report)]
    cli.main(args)
    assert "Export conformance: valid" in capsys.readouterr().out
    weights = output / "weights.bin"
    inode = weights.stat().st_ino
    report.write_text("stale report")
    cli.main([*args, "--quiet"])
    assert not capsys.readouterr().out
    assert weights.stat().st_ino == inode
    assert sorted(p.name for p in output.iterdir()) == [
        "sr_1080p.onnx",
        "sr_720p.onnx",
        "weights.bin",
    ]
    evidence = json.loads(report.read_text())
    assert [entry["path"] for entry in evidence["exports"]] == ["sr_1080p.onnx", "sr_720p.onnx"]
    for entry in evidence["exports"]:
        assert entry["onnx_bundle"] == inspect_onnx_bundle(output / entry["path"]).identity()


@pytest.mark.parametrize("failure", ["second", "weights", "source", "report", "rename"])
def test_failed_export_preserves_previous_set(
    exporter, tmp_path, failure, monkeypatch, make_weighted_onnx, capsys
):
    output = tmp_path / "out"
    output.mkdir()
    report = output / "sr.export-conformance.json"
    source = tmp_path / "source.pth"
    for name in (report.name, "sr_720p.onnx", "sr_1080p.onnx"):
        (output / name).write_bytes(name.encode())
    previous = {p: p.read_bytes() for p in output.iterdir()}
    real_replace = os.replace

    def export(model, height, width, path, *, scale, quiet):
        if height == 1080:
            assert {p: p.read_bytes() for p in previous} == previous
            if failure == "second":
                raise RuntimeError("second export failed")
            if failure == "source":
                source.write_bytes(b"changed by another process")
        weight = 0.75 if failure == "weights" and height == 1080 else 0.5
        make_weighted_onnx(Path(path), weight, external=True)

    def replace(src, dest):
        if dest == report:
            assert (output / "weights.bin").is_file()
            raise OSError("report rename failed")
        real_replace(src, dest)

    monkeypatch.setattr(cli, "export_onnx", export)
    if failure == "rename":
        monkeypatch.setattr(os, "replace", replace)
    if failure == "report":
        monkeypatch.setattr(
            cli, "write_conformance_report", Mock(side_effect=OSError("report failed"))
        )
    with pytest.raises(SystemExit) as exc:
        cli.main([*exporter, "--quiet"])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert {
        "second": "second export failed",
        "source": "Checkpoint changed",
        "weights": "Conflicting external output weights",
        "report": "report failed",
        "rename": "report rename failed",
    }[failure] in captured.err
    assert {p: p.read_bytes() for p in output.iterdir()} == previous
    assert source.read_bytes() == (
        b"changed by another process" if failure == "source" else b"checkpoint"
    )
