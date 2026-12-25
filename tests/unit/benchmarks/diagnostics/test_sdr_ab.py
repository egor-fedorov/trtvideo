"""The isolated SDR check must not mistake invalid trials for a rollout decision."""

import json
import sys
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.scripts.diagnostics import sdr_ab as ab


def sample(ms, **kwargs):
    return {
        "relative_ns": ms * 1_000_000,
        "clock_mask": 4,
        "foreign_process": False,
        "process_bytes": 64 << 20,
        **kwargs,
    }


@pytest.mark.parametrize("missing", ["tensorrt-cu13", "nvidia-cuda-nvrtc"])
def test_missing_native_metadata_is_a_cli_error_before_nvml(tmp_path, monkeypatch, capsys, missing):
    dest = tmp_path / "output"
    nv = Mock()

    def version(name):
        if name == missing:
            raise PackageNotFoundError(name)
        return "1"

    monkeypatch.setattr(ab, "version", version)
    monkeypatch.setattr(ab.importlib, "import_module", lambda _: nv)
    monkeypatch.setattr(
        sys, "argv", ["sdr_ab", "--engine", "span.engine", "--output-dir", str(dest)]
    )
    with pytest.raises(SystemExit) as exc:
        ab.main()
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert missing in error and "--extra gpu --group benchmark" in error
    assert "Traceback" not in error
    nv.nvmlInit.assert_not_called()
    assert not dest.exists()


def test_output_must_be_ignored_even_through_symlink(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    link = tmp_path / "link"
    link.symlink_to(checkout)
    monkeypatch.setattr(ab, "ROOT", checkout)
    git = Mock(return_value=SimpleNamespace(returncode=1))
    monkeypatch.setattr(ab.subprocess, "run", git)
    nv = Mock()
    with pytest.raises(ValueError, match="Git-ignored"):
        ab.run(nv, tmp_path / "engine", link / "results")
    git.assert_called_once_with(["git", "check-ignore", "-q", "--", "results/"], cwd=checkout)
    nv.nvmlInit.assert_not_called()
    assert not (checkout / "results").exists()
    git.return_value.returncode = 0
    ab.check_destination(checkout / "artefacts" / "new")
    assert git.call_args.args[0][-1] == "artefacts/new/"


def test_cleanup_reaps_child_that_exited_before_kill(tmp_path, monkeypatch):
    child = Mock(pid=123)
    child.poll.return_value = None
    monkeypatch.setattr(ab.subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(ab.os, "pidfd_open", Mock(side_effect=OSError("pidfd failed")))
    monkeypatch.setattr(ab.os, "killpg", Mock(side_effect=ProcessLookupError))
    with pytest.raises(OSError, match="pidfd failed"):
        ab.measure(None, None, [], tmp_path, tmp_path)
    child.wait.assert_called_once_with()


def test_module_evidence_is_checkout_relative(tmp_path, monkeypatch):
    module = tmp_path / "src/trtvideo/video/nvcodec/sdr_processor.py"
    cli = tmp_path / "src/trtvideo/cli/main.py"
    module.parent.mkdir(parents=True)
    cli.parent.mkdir(parents=True)
    module.touch()
    cli.write_text("def main(): return 0")
    monkeypatch.setattr(ab, "ROOT", tmp_path)
    monkeypatch.setattr(ab, "MODULE", module)
    monkeypatch.setattr(ab, "sample", lambda *_: sample(1))
    monkeypatch.setattr(ab, "telemetry", lambda *_: {})
    usage = Mock(
        side_effect=[
            SimpleNamespace(ru_utime=9.0, ru_stime=3.0),
            SimpleNamespace(ru_utime=9.5, ru_stime=3.25),
        ]
    )
    monkeypatch.setattr(ab.resource, "getrusage", usage)
    argv = [sys.executable, "-B", "-S", "-c", ab.CHILD, ab.CONTROL]
    row = ab.measure(None, None, argv, tmp_path, tmp_path)
    assert row["cpu_sec"] == 0.75
    assert row["cpu_cores"] == 750_000_000 / row["wall_ns"]
    assert row["module_path"] == "src/trtvideo/video/nvcodec/sdr_processor.py"
    assert (tmp_path / "module.txt").read_text().strip() == row["module_path"]


def test_telemetry_includes_process_boundaries_and_retains_power_cap():
    nv = SimpleNamespace(nvmlClocksThrottleReasonSwPowerCap=4)
    samples = [sample(5, process_bytes=None), sample(25), sample(45, clock_mask=0)]
    summary = ab.telemetry(nv, samples, 120_000_000)
    assert summary == {
        "sample_count": 3,
        "memory_samples": 2,
        "peak_process_mib": 64,
        "max_gap_ms": 75,
        "max_memory_gap_ms": 20,
        "clock_masks": [0, 4],
        "clock_reasons": ["sw_power_cap"],
    }


def test_process_memory_coverage_excludes_only_context_setup_and_teardown():
    samples = [sample(t, process_bytes=None) for t in range(20, 200, 20)]
    samples.extend([sample(200), sample(300, process_bytes=120 << 20)])
    samples.extend(sample(t, process_bytes=None) for t in range(320, 500, 20))
    summary = ab.telemetry(SimpleNamespace(), samples, 500_000_000)
    assert summary["memory_samples"] == 2
    assert summary["max_memory_gap_ms"] == 100
    assert summary["peak_process_mib"] == 120


@pytest.mark.parametrize("missing", [1, 47])
def test_board_polls_cannot_hide_a_missing_process_peak(missing):
    samples = [sample(20)]
    samples.extend(sample(t, process_bytes=120 << 20) for t in range(40, 980, 20))
    samples.append(sample(980))
    nv = SimpleNamespace()
    full = ab.telemetry(nv, samples, 1_000_000_000)
    assert full["peak_process_mib"] == 120
    assert full["max_memory_gap_ms"] == full["max_gap_ms"] == 20
    for row in samples[1 : missing + 1]:
        row["process_bytes"] = None
    with pytest.raises(ValueError, match=f"VRAM coverage .*{(missing + 1) * 20} ms"):
        ab.telemetry(nv, samples, 1_000_000_000)


@pytest.mark.parametrize(
    ("samples", "reason"),
    [
        ([sample(5, foreign_process=True)], "Foreign"),
        ([sample(5, clock_mask=32)], "sw_thermal_slowdown"),
        ([sample(50, process_bytes=None)], "VRAM"),
        ([sample(50)], "VRAM"),
        ([sample(20), sample(40, process_bytes=-1)], "VRAM"),
        ([sample(20), sample(40, process_bytes=True)], "VRAM"),
        ([sample(20, process_bytes=0), sample(40, process_bytes=0)], "VRAM"),
        ([sample(101)], "coverage"),
        ([sample(1), sample(102)], "coverage"),
        ([sample(5)], "coverage"),
        ([sample(50), sample(49)], "coverage"),
    ],
)
def test_bad_samples_do_not_count_as_evidence(samples, reason):
    nv = SimpleNamespace(nvmlClocksThrottleReasonSwThermalSlowdown=32)
    with pytest.raises(ValueError, match=reason):
        ab.telemetry(nv, samples, 110_000_000)


def test_wrong_backend_rejects_an_otherwise_successful_child(tmp_path, monkeypatch):
    monkeypatch.setattr(ab, "measure", Mock(return_value={}))
    fallback = {
        "backend": ab.CONTROL,
        "nvrtc_version": None,
        "fallback_reason": "nvrtc-unavailable",
    }
    markers = SimpleNamespace(sdr_conversion=fallback, processed_frames=17)
    monkeypatch.setattr(ab, "load_frame_markers", lambda _: markers)
    with pytest.raises(ValueError, match="Unexpected conversion"):
        ab.trial(
            None, None, tmp_path / "engine", tmp_path / "run", tmp_path / "cache", ab.FUSED, 17
        )


@pytest.mark.parametrize(
    ("delay", "gains", "peak", "passed"),
    [
        (100, [0, 1, 1, 1], 99, True),
        (100.000001, [0, 1, 1, 1], 99, False),
        (101, [0, 1, 1, 1], 99, False),
        (100, [0, 0, 3, 3], 99, False),
        (100, [0, 0.9, 1, 3], 99, False),
        (100, [0, 1, 1, 1], 100, False),
    ],
)
def test_thresholds_apply_to_complete_pairs_only(delay, gains, peak, passed):
    memory = {ab.CONTROL: [100] * 4, ab.FUSED: [peak] * 4}
    assert ab.decision([delay] * 4, gains, memory)["passed"] is passed
    with pytest.raises(ValueError, match="Incomplete"):
        ab.decision([delay] * 3, gains, memory)


@pytest.mark.parametrize("scenario", ["pass", "below_threshold", "output", "source"])
def test_protocol_precedes_trials_and_decision_requires_matching_evidence(
    tmp_path, monkeypatch, scenario
):
    dest = tmp_path / "ab"
    nv = Mock()
    nv.nvmlDeviceGetCount.return_value = 1
    nv.nvmlDeviceGetGraphicsRunningProcesses.return_value = []
    nv.nvmlDeviceGetComputeRunningProcesses.return_value = []
    nv.nvmlDeviceGetName.return_value = "GPU"
    nv.nvmlSystemGetDriverVersion.return_value = "1"
    nv.nvmlDeviceGetPowerManagementLimit.return_value = 165000
    monkeypatch.setattr(ab, "version", lambda _: "1")
    monkeypatch.setattr(ab.subprocess, "check_output", lambda *a, **k: "ffmpeg")
    identity = {"revision": "head", "processor_sha256": "source"}
    monkeypatch.setattr(ab, "sources", lambda _: identity)
    calls = []

    def trial(nv, gpu, engine, work, cache, arm, frames):
        assert (dest / "protocol.json").is_file()
        calls.append((frames, arm, cache))
        fused = arm == ab.FUSED
        if frames == 1000:
            control_ns = 10_099_999_999 if scenario == "below_threshold" else 10_100_000_000
            wall_ns = 10_000_000_000 if fused else control_ns
        else:
            wall_ns = 10_000_000 if fused else 9_000_000
        return {
            "output_sha256": "other" if scenario == "output" and fused else str(frames),
            "processor_sha256": "changed" if scenario == "source" and fused else "source",
            "peak_process_mib": 80 if fused else 100,
            "wall_ns": wall_ns,
            "fps": round(frames * 1e9 / wall_ns, 2),
        }

    monkeypatch.setattr(ab, "trial", trial)
    if scenario in ("output", "source"):
        with pytest.raises(ValueError, match="Output mismatch|module changed"):
            ab.run(nv, tmp_path / "engine", dest)
        assert not (dest / "decision.json").exists()
        return
    assert ab.run(nv, tmp_path / "engine", dest) is (scenario == "pass")
    protocol = json.loads((dest / "protocol.json").read_text())
    assert "uuid" not in protocol
    assert protocol["require_continuous_process_memory"] is True
    assert protocol["packages"]["tensorrt-cu13"] == "1"
    nv.nvmlDeviceGetUUID.assert_not_called()
    nv.nvmlShutdown.assert_called_once_with()
    order = [ab.CONTROL, ab.FUSED, ab.FUSED, ab.CONTROL] * 2
    assert [arm for _, arm, _ in calls] == [*order, ab.CONTROL, ab.FUSED, *order]
    assert [frames for frames, _, _ in calls] == [17] * 10 + [1000] * 8
    assert len({cache for _, _, cache in calls[:8]}) == 8
    assert {cache for _, _, cache in calls[8:]} == {dest / "warm-cache"}
    result = json.loads((dest / "decision.json").read_text())
    assert result["median_cold_delta_ms"] == 1
    assert result["median_paired_fps_gain_pct"] == (1 if scenario == "pass" else 0.99999999)
    assert result["passed"] is (scenario == "pass")
    with pytest.raises(FileExistsError):
        ab.run(nv, tmp_path / "engine", dest)
