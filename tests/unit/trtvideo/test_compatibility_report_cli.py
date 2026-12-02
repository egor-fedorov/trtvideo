from pathlib import Path
from unittest.mock import Mock

import pytest

from trtvideo.cli import compatibility_report as cli
from trtvideo.compatibility.evidence import CompatibilityEvidenceError


@pytest.fixture
def arguments() -> list[str]:
    return [
        "--model-name",
        "example",
        "--model-source",
        "https://example.org/model",
        "--model-license",
        "MIT",
        "--source-format",
        "onnx",
        "--source-artifact",
        "model.onnx",
        "--engine",
        "model.engine",
        "--input",
        "input.mp4",
        "--processed-output",
        "output.mp4",
        "--commands-file",
        "commands.txt",
        "--output-dir",
        "report",
    ]


@pytest.mark.parametrize(
    ("status", "errors", "code"),
    [
        ("valid", [], 0),
        ("invalid", ["frame count mismatch"], 2),
    ],
)
def test_report_result(arguments, monkeypatch, capsys, status, errors, code):
    generate = Mock(
        return_value={
            "status": status,
            "errors": errors,
            "written_files": {"json": "report/result.json", "markdown": "report/issue.md"},
        }
    )
    monkeypatch.setattr(cli, "generate_compatibility_report", generate)
    monkeypatch.setenv("TRTVIDEO_IMAGE_REF", "image:tested")

    assert cli.main(arguments) == code

    generate.assert_called_once()
    (request,) = generate.call_args.args
    assert request.source_format == "onnx"
    assert request.source_artifact == Path("model.onnx")
    assert request.output_video == Path("output.mp4")
    assert request.image_reference == "image:tested"
    assert request.expected_frames == 120
    stdout, stderr = capsys.readouterr()
    assert stdout.splitlines() == [
        f"Compatibility report {status}: report/result.json",
        "Issue body: report/issue.md",
        *(f"  - {error}" for error in errors),
    ]
    assert not stderr


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (CompatibilityEvidenceError("missing commands"), "missing commands"),
        (
            PermissionError("/private/host/path"),
            "Cannot write compatibility report (PermissionError)",
        ),
    ],
)
def test_report_failure(arguments, monkeypatch, capsys, failure, message):
    monkeypatch.setattr(cli, "generate_compatibility_report", Mock(side_effect=failure))

    assert cli.main(arguments) == 2
    assert capsys.readouterr() == ("", f"ERROR: {message}\n")


def test_rejects_unknown_source_format_before_collecting_evidence(arguments, monkeypatch, capsys):
    generate = Mock()
    monkeypatch.setattr(cli, "generate_compatibility_report", generate)
    arguments[arguments.index("onnx")] = "engine"

    with pytest.raises(SystemExit) as exc:
        cli.main(arguments)

    assert exc.value.code == 2
    assert "--source-format" in capsys.readouterr().err
    generate.assert_not_called()
