"""CUDA wait comparisons must isolate the CLI policy and reject incomplete data."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from benchmarks.scripts.diagnostics import cuda_wait_ab as ab


@pytest.mark.parametrize(
    ("policy", "flags", "valid"),
    [("auto", 8, True), ("blocking", 12, True), ("auto", 12, False), ("blocking", 8, False)],
)
def test_trial_checks_effective_flags_and_full_decode(tmp_path, monkeypatch, policy, flags, valid):
    def trial(nv, gpu, engine, work, cache, backend, frames, *, child_args):
        assert backend == ab.sdr.FUSED
        assert "FUSED_SDR_DEFAULT" not in child_args[0]
        assert child_args[2:] == ["--cuda-wait", policy]
        Path(child_args[1]).write_text(str(flags))
        return {}

    validate = Mock(return_value={"valid": True})
    monkeypatch.setattr(ab.sdr, "trial", trial)
    monkeypatch.setattr(ab, "validate_output", validate)
    args = (None, None, tmp_path / "model", tmp_path, policy, 1000)
    if not valid:
        with pytest.raises(ValueError, match="context flags"):
            ab.trial(*args)
        validate.assert_not_called()
        return
    result = ab.trial(*args)
    assert result["context_flags"] == flags
    contract = validate.call_args.args[1]
    assert (contract.frames, contract.target_bitrate_mbps) == (1000, 12)
    validate.return_value = {"valid": False, "errors": ["not decodable"]}
    with pytest.raises(ValueError, match="not decodable"):
        ab.trial(*args)


@pytest.mark.parametrize(
    ("wall", "cpu", "wins", "passed"),
    [(9700, 0.5, 3, True), (9699, 0.5, 3, False), (9700, 0.81, 4, False), (9700, 0.5, 2, False)],
)
def test_decision_uses_raw_wall_times_and_paired_cpu(wall, cpu, wins, passed):
    pairs = [
        {
            "auto": {"wall_ns": wall, "cpu_cores": 1, "fps": 10},
            "blocking": {"wall_ns": 10_000, "cpu_cores": cpu if i < wins else 1, "fps": 10},
        }
        for i in range(4)
    ]
    summary = ab.summarize(pairs)
    assert summary["cpu_wins"] == wins
    assert summary["passed"] is passed
    with pytest.raises(ValueError, match="Incomplete"):
        ab.summarize(pairs[:-1])
    pairs[0]["blocking"]["cpu_cores"] = float("nan")
    with pytest.raises(ValueError, match="timing"):
        ab.summarize(pairs)


@pytest.mark.parametrize("failure", [None, "output", "source", "busy", "power", "launch"])
def test_only_complete_dedicated_runs_can_write_a_decision(tmp_path, monkeypatch, failure):
    nv = Mock()
    nv.nvmlDeviceGetCount.return_value = 1
    nv.nvmlDeviceGetGraphicsRunningProcesses.return_value = [1] if failure == "busy" else []
    nv.nvmlDeviceGetComputeRunningProcesses.return_value = []
    nv.nvmlDeviceGetName.return_value = "GPU"
    nv.nvmlSystemGetDriverVersion.return_value = "1"
    nv.nvmlDeviceGetPowerManagementLimit.return_value = 165000
    monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", "1" if failure == "launch" else "0")
    monkeypatch.setattr(ab.sdr, "version", lambda _: "1")
    monkeypatch.setattr(ab.sdr.subprocess, "check_output", lambda *a, **k: "ffmpeg")
    dest = tmp_path / "test"
    calls = []
    engines = {model: tmp_path / model for model in ab.FRAMES}
    for engine in engines.values():
        Path(f"{engine}.json").write_text("manifest")
    monkeypatch.setattr(
        ab.sdr, "sources", lambda path: {"processor_sha256": "src", "engine_sha256": path.name}
    )

    def trial(nv, gpu, engine, work, policy, frames):
        assert (dest / "protocol.json").is_file()
        work.mkdir()
        calls.append((engine.name, policy, frames))
        if failure == "source":
            Path(f"{engine}.json").write_text("replaced")
        if failure == "power":
            nv.nvmlDeviceGetPowerManagementLimit.return_value = 150000
        return {
            "processor_sha256": "src",
            "output_sha256": "bad"
            if failure == "output" and len(calls) == 20
            else f"{engine}-{frames}",
            "cpu_cores": 0.1 if policy == "blocking" and frames > 17 else 1,
            "wall_ns": 1000,
            "fps": frames,
        }

    monkeypatch.setattr(ab, "trial", trial)
    if failure:
        with pytest.raises(ValueError, match="mismatch|changed|dedicated|CUDA_LAUNCH_BLOCKING"):
            ab.run(nv, engines, dest)
        assert not (dest / "decision.json").exists()
        if failure in ("busy", "launch"):
            assert not calls and not dest.exists()
        return
    assert ab.run(nv, engines, dest)
    assert len(calls) == 20 and all(count == 17 for _, _, count in calls[:4])
    for model, frames in ab.FRAMES.items():
        assert [(arm, n) for name, arm, n in calls[4:] if name == model] == [
            ("auto", frames),
            ("blocking", frames),
            ("blocking", frames),
            ("auto", frames),
        ] * 2
    decision = json.loads((dest / "decision.json").read_text())
    assert decision["passed"]
    assert decision["models"]["span"]["paired_cpu_cores_saved"] == [0.9] * 4
    nv.nvmlShutdown.assert_called_once_with()
