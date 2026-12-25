from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from trtvideo.cli import compatibility_check, compatibility_report, doctor, process
from trtvideo.cli.main import main
from trtvideo.demo import workflow as demo_workflow
from trtvideo.demo.config import DemoPaths


@pytest.mark.parametrize(
    ("arguments", "root", "gpu_id", "force"),
    [
        ([], Path(".demo"), 0, False),
        (["--root", "sample", "--gpu-id", "2", "--force"], Path("sample"), 2, True),
    ],
)
def test_public_demo_runs_workflow(arguments, root, gpu_id, force, monkeypatch, capsys) -> None:
    calls = []

    def fake_demo(root, *, gpu_id, force):
        calls.append((root, gpu_id, force))
        return DemoPaths.under(root)

    monkeypatch.delenv("TRTVIDEO_IMAGE_VARIANT", raising=False)
    monkeypatch.setattr("trtvideo.cli.demo.missing_export_modules", lambda: [])
    monkeypatch.setattr("trtvideo.cli.demo.find_spec", lambda name: object())
    monkeypatch.setattr(demo_workflow, "run_demo", fake_demo)

    assert main(["demo", *arguments]) == 0
    assert calls == [(root, gpu_id, force)]
    output = capsys.readouterr().out
    assert f"Output: {root}/output/demo_1440p.mp4" in output
    assert f"Report: {root}/demo-result.json" in output


def test_public_demo_requires_model_tools_before_writing(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.delenv("TRTVIDEO_IMAGE_VARIANT", raising=False)
    monkeypatch.setattr("trtvideo.cli.demo.missing_export_modules", lambda: ["torch"])
    root = tmp_path / "demo"

    assert main(["demo", "--root", str(root)]) == 2
    assert "trtvideo[demo]" in capsys.readouterr().err
    assert not root.exists()


def test_public_demo_rejects_production_even_with_export_tools(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TRTVIDEO_IMAGE_VARIANT", "production")
    monkeypatch.setattr("trtvideo.cli.demo.missing_export_modules", lambda: [])
    monkeypatch.setattr("trtvideo.cli.demo.find_spec", lambda name: object())
    assert main(["demo", "--root", str(tmp_path / "demo")]) == 2
    assert "ghcr.io/egor-fedorov/trtvideo-model-tools" in capsys.readouterr().err
    assert not (tmp_path / "demo").exists()


def test_public_demo_help_needs_no_model_tools(monkeypatch, capsys) -> None:
    monkeypatch.setenv("PATH", "")
    with pytest.raises(SystemExit) as exc:
        main(["demo", "--help"])
    assert exc.value.code == 0
    assert "usage: trtvideo demo" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("command", "option"),
    [
        ("export-onnx", "--conformance-report"),
        ("prepare-onnx", "--precision"),
        ("build-engine", "--min-shape"),
        ("prepare-compatibility-input", "--source-cache"),
    ],
)
def test_tool_help_is_discoverable_without_native_dependencies(command, option, capsys):
    for arguments in (["--help"], [command, "--help"]):
        with pytest.raises(SystemExit) as exc:
            main(arguments)
        assert exc.value.code == 0
        captured = capsys.readouterr()
        assert command in captured.out and not captured.err
    assert f"usage: trtvideo {command} " in captured.out
    assert option in captured.out


@pytest.mark.parametrize("variant", ["production", "model-tools", "benchmark", None])
def test_help_lists_commands_for_the_selected_image(variant, monkeypatch, capsys):
    if variant is None:
        monkeypatch.delenv("TRTVIDEO_IMAGE_VARIANT", raising=False)
    else:
        monkeypatch.setenv("TRTVIDEO_IMAGE_VARIANT", variant)
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for command in (
        "doctor",
        "compatibility-check",
        "compatibility-report",
        "prepare-compatibility-input",
        "build-engine",
    ):
        assert command in help_text
    assert ("static ONNX only" in help_text) == (variant == "production")
    for command in ("demo", "export-onnx", "prepare-onnx"):
        assert (command in help_text) == (variant != "production")


@pytest.mark.parametrize("command", ["export-onnx", "prepare-onnx"])
def test_production_redirects_conversion_commands_to_model_tools(command, monkeypatch, capsys):
    monkeypatch.setenv("TRTVIDEO_IMAGE_VARIANT", "production")
    assert main([command, "--quiet"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert command in captured.err and "ghcr.io/egor-fedorov/trtvideo-model-tools" in captured.err


@pytest.mark.parametrize("command", ["export-onnx", "prepare-onnx", "build-engine"])
def test_missing_source_only_writes_to_stderr(command, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("trtvideo.cli.export_onnx.missing_export_modules", lambda: [])
    missing = str(tmp_path / "missing")
    args = ["--model-path", missing] if command == "export-onnx" else [missing]
    with pytest.raises(SystemExit) as exc:
        main([command, "--quiet", *args])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "ERROR:" in captured.err and missing in captured.err


def test_dispatcher_routes_doctor_arguments(monkeypatch) -> None:
    received: list[str] = []

    def fake_doctor(arguments) -> int:
        received.extend(arguments)
        return 7

    monkeypatch.setattr(doctor, "main", fake_doctor)

    assert main(["doctor", "--gpu-id", "1"]) == 7
    assert received == ["--gpu-id", "1"]


def test_dispatcher_preserves_processing_arguments(monkeypatch) -> None:
    received: list[str] = []

    def fake_process(arguments) -> None:
        received.extend(arguments)

    monkeypatch.setattr(process, "main", fake_process)

    assert main(["--engine", "model.engine", "--input", "input.mp4"]) is None
    assert received == ["--engine", "model.engine", "--input", "input.mp4"]


def test_dispatcher_routes_compatibility_report_arguments(monkeypatch) -> None:
    received: list[str] = []

    def fake_report(arguments) -> int:
        received.extend(arguments)
        return 2

    monkeypatch.setattr(compatibility_report, "main", fake_report)

    assert main(["compatibility-report", "--model-name", "example"]) == 2
    assert received == ["--model-name", "example"]


def test_dispatcher_routes_compatibility_check_arguments(monkeypatch) -> None:
    received: list[str] = []

    def fake_check(arguments) -> int:
        received.extend(arguments)
        return 3

    monkeypatch.setattr(compatibility_check, "main", fake_check)

    assert main(["compatibility-check", "--checkpoint", "model.pth"]) == 3
    assert received == ["--checkpoint", "model.pth"]


def test_compatibility_check_rejects_checkpoint_in_production_image(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setenv("TRTVIDEO_IMAGE_VARIANT", "production")

    result = compatibility_check.main(
        [
            "--checkpoint",
            str(tmp_path / "model.pth"),
            "--model-name",
            "example",
            "--model-source",
            "https://example.test/model",
            "--model-license",
            "MIT",
            "--output-dir",
            str(tmp_path / "report"),
        ]
    )

    assert result == 2
    assert "Checkpoint compatibility requires the model-tools image" in capsys.readouterr().err


def test_compatibility_check_accepts_static_onnx_in_production_image(
    tmp_path,
    monkeypatch,
) -> None:
    source = tmp_path / "model.onnx"
    source.write_bytes(b"onnx")
    plan = SimpleNamespace(steps=(SimpleNamespace(key="engine"),))
    executed = []
    monkeypatch.setenv("TRTVIDEO_IMAGE_VARIANT", "production")
    monkeypatch.setattr(compatibility_check, "build_plan", lambda _options: plan)
    monkeypatch.setattr(compatibility_check, "run_workflow", executed.append)

    result = compatibility_check.main(
        [
            "--onnx",
            str(source),
            "--model-name",
            "example",
            "--model-source",
            "https://example.test/model",
            "--model-license",
            "MIT",
            "--output-dir",
            str(tmp_path / "report"),
        ]
    )

    assert result == 0
    assert executed == [plan]


def test_compatibility_check_rejects_dynamic_onnx_in_production_image(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    source = tmp_path / "model.onnx"
    source.write_bytes(b"onnx")
    plan = SimpleNamespace(steps=(SimpleNamespace(key="prepare"),))
    monkeypatch.setenv("TRTVIDEO_IMAGE_VARIANT", "production")
    monkeypatch.setattr(compatibility_check, "build_plan", lambda _options: plan)
    monkeypatch.setattr(
        compatibility_check,
        "run_workflow",
        lambda _plan: pytest.fail("dynamic ONNX must not execute"),
    )

    result = compatibility_check.main(
        [
            "--onnx",
            str(source),
            "--model-name",
            "example",
            "--model-source",
            "https://example.test/model",
            "--model-license",
            "MIT",
            "--output-dir",
            str(tmp_path / "report"),
        ]
    )

    assert result == 2
    assert "Dynamic ONNX compatibility requires the model-tools image" in capsys.readouterr().err
