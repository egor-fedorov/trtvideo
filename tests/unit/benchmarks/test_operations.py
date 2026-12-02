import json
from dataclasses import replace
from pathlib import Path

import pytest

from benchmarks.scripts.runtime import docker
from benchmarks.scripts.workflow import operations as ops

JOB = ops.Job(
    "benchmarks/workloads/span.json",
    "720p",
    "models/engine with spaces",
    "models/tas.engine",
    "models/test.onnx",
    gpu_id=2,
)


@pytest.fixture
def commands(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(docker, "output", lambda *a, **kw: "sha256:test")
    monkeypatch.setattr(docker, "execute", lambda argv, root: seen.append(argv) or 0)
    for folder in ("models", "videos", "benchmarks"):
        (tmp_path / folder).mkdir()
    return seen


@pytest.mark.parametrize("who", ["trtvideo", "vstrt", "tas", "trtexec"])
def test_measured_command(tmp_path, commands, who):
    job = replace(
        JOB,
        args=("--frames", "120"),
        tas_args=("--writer", "nelux"),
        vstrt_args=("--num-streams", "3"),
    )
    assert ops.run(tmp_path, "run-" + who, job) == 0
    (cmd,) = commands
    assert cmd[:3] == ["docker", "run", "--rm"]
    assert cmd[cmd.index("--gpus") + 1] == "all"
    assert ("--network" in cmd) == (who == "tas")
    assert "TRTVIDEO_IMAGE_ID=sha256:test" in cmd and "TRTVIDEO_BENCHMARK_TIMEOUT_SECONDS" in cmd
    assert cmd[cmd.index("--engine") + 1] == "/app/" + job.model(who)
    assert cmd[cmd.index("--gpu-id") + 1] == "2"
    assert cmd[cmd.index("--frames") + 1 :] == ["120", *job.options(who)]
    assert f"benchmarks.scripts.runners.{who}" in cmd
    assert f"{tmp_path}/models:/app/models" + ("" if who == "trtvideo" else ":ro") in cmd


def test_engine_builder_pins(tmp_path, commands):
    metadata = json.loads(Path("benchmarks/implementations.json").read_text())["implementations"]
    assert docker.BASE.startswith(metadata["trtexec"]["source"] + "@sha256:")
    assert ops.run(tmp_path, "build-project-engine", JOB) == 0
    assert commands[-1][-7:] == [
        "--gpu-id",
        "2",
        "/app/models/test.onnx",
        "-o",
        "/app/" + JOB.engine,
        "--timing-cache",
        f"/app/models/cache/benchmark-trt{metadata['vstrt']['tensorrt_version']}.cache",
    ]
    assert ops.run(tmp_path, "build-tas-engine", JOB) == 0
    assert "benchmarks.scripts.workloads.build_tas_engine" in commands[-1]
    assert commands[-1][-4:] == ["--output", "/app/models/tas.engine", "--gpu-id", "2"]


def test_reused_controls_only_capture_tas(tmp_path, commands):
    job = replace(JOB, tensor_control="artefacts/tc", product_control="artefacts/pc")
    assert ops.run(tmp_path, "quality-gates", job) == 0
    assert len(commands) == 6
    assert all(("--network" in cmd) == ("--gpus" in cmd) for cmd in commands)
    assert "/app/artefacts/tc/production/trtvideo/manifest.json" in commands[2]
    assert "/app/artefacts/pc/trtvideo/run-01/manifest.json" in commands[-1]


def test_partial_round_is_not_reused(tmp_path, commands, monkeypatch):
    for path in (JOB.engine, JOB.tas_engine):
        (tmp_path / path).touch()
    config_dir = "artefacts/campaign"
    job = replace(JOB, output_dir=config_dir)
    (tmp_path / config_dir / "trtvideo/round-01").mkdir(parents=True)
    from benchmarks.scripts.campaign.core import CONFIG_NAME, CampaignConfig, write_campaign_config

    write_campaign_config(
        tmp_path / config_dir / CONFIG_NAME,
        CampaignConfig.create(
            execution_profile=job.profile, implementation_arguments={"vstrt": "", "tas": ""}
        ),
    )
    monkeypatch.setattr(docker, "output", lambda *a, **kw: "" if "status" in a else "HEAD")
    with pytest.raises(ValueError, match="Partial round"):
        ops.run(tmp_path, "run-comparative", replace(job, resume=True))
    assert not any("--gpus" in cmd for cmd in commands)
