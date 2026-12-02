import json
import sys

import pytest

from benchmarks.scripts.quality import compare


@pytest.mark.parametrize(
    ("stage", "status", "code"),
    [
        ("preprocessing", "complete", 0),
        ("preprocessing", "valid", 2),
        ("inference", "valid", 0),
        ("inference", "invalid", 2),
        ("product-output", "valid", 0),
        ("product-output", "invalid", 2),
    ],
)
def test_comparison_exit_status_and_artifact(tmp_path, monkeypatch, stage, status, code):
    dest = tmp_path / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare",
            stage,
            "--manifest",
            "benchmarks/workloads/liveaction_span_madrid.json",
            "--reference",
            "project",
            "--candidate",
            "vs",
            "--candidate",
            "tas",
            "--output",
            str(dest),
        ],
    )
    monkeypatch.setattr(compare, "validate_report_scope", lambda *a, **kw: None)

    def captured(ref, candidates, **kwargs):
        assert ref.name == "project" and [c.name for c in candidates] == ["vs", "tas"]
        return {"status": status}

    for function in (
        "compare_preprocessing_captures",
        "compare_inference_captures",
        "compare_product_outputs",
    ):
        monkeypatch.setattr(compare, function, captured)
    if code:
        with pytest.raises(SystemExit) as exc:
            compare.main()
        assert exc.value.code == code
    else:
        compare.main()
    report = json.loads(dest.read_bytes())
    assert report["status"] == status
    assert ("contract_version" in report) == (stage != "product-output")
