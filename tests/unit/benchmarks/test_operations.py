import json
from dataclasses import replace
from pathlib import Path
from subprocess import CompletedProcess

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
    assert "HOME=/tmp" in cmd
    assert cmd[cmd.index("--gpus") + 1] == "device=2"
    assert "TRTVIDEO_BENCHMARK_HOST_GPU_ID=2" in cmd
    assert ("--network" in cmd) == (who == "tas")
    assert "TRTVIDEO_IMAGE_ID=sha256:test" in cmd and "TRTVIDEO_BENCHMARK_TIMEOUT_SECONDS" in cmd
    assert cmd[cmd.index("--engine") + 1] == "/app/" + job.model(who)
    if who == "trtexec":
        assert cmd[cmd.index("--onnx") + 1] == "/app/" + job.onnx
    assert cmd[cmd.index("--gpu-id") + 1] == "0"
    assert cmd[cmd.index("--frames") + 1 :] == ["120", *job.options(who)]
    assert f"benchmarks.scripts.runners.{who}" in cmd
    assert f"{tmp_path}/models:/app/models" + ("" if who == "trtvideo" else ":ro") in cmd


def test_engine_builder_pins(tmp_path, commands):
    metadata = json.loads(Path("benchmarks/implementations.json").read_text())["implementations"]
    assert docker.BASE.startswith(metadata["trtexec"]["source"] + "@sha256:")
    assert ops.run(tmp_path, "build-project-engine", JOB) == 0
    assert commands[-1][-7:] == [
        "--gpu-id",
        "0",
        "/app/models/test.onnx",
        "-o",
        "/app/" + JOB.engine,
        "--timing-cache",
        f"/app/models/cache/benchmark-trt{metadata['vstrt']['tensorrt_version']}.cache",
    ]
    assert ops.run(tmp_path, "build-tas-engine", JOB) == 0
    assert "benchmarks.scripts.workloads.build_tas_engine" in commands[-1]
    assert commands[-1][commands[-1].index("--network") + 1] == "none"
    assert commands[-1][-4:] == ["--output", "/app/models/tas.engine", "--gpu-id", "0"]
    assert all(c[c.index("--gpus") + 1] == "device=2" for c in commands)


def test_reused_controls_only_capture_tas(tmp_path, commands):
    job = replace(JOB, tensor_control="artefacts/tc", product_control="artefacts/pc")
    assert ops.run(tmp_path, "quality-gates", job) == 0
    assert len(commands) == 6
    for cmd in commands:
        if "--gpus" in cmd:
            assert cmd[cmd.index("--gpus") + 1] == "device=2"
            assert cmd[cmd.index("--gpu-id") + 1] == "0"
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


@pytest.mark.parametrize("who", ["vstrt", "tas", "trtexec", "nsight"])
def test_plan_on_clean_checkout(tmp_path, monkeypatch, who):
    seen = []
    monkeypatch.setattr(docker, "output", lambda *a, **k: "sha256:test")
    monkeypatch.setattr(docker, "execute", lambda argv, root: seen.append(argv) or 0)
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / JOB.manifest).parent.mkdir()
    (tmp_path / JOB.manifest).touch()
    (tmp_path / "benchmarks/implementations.json").touch()
    assert ops.run(tmp_path, "plan-" + who, JOB) == 0
    (cmd,) = seen
    assert "--dry-run" in cmd and "--gpus" not in cmd
    assert cmd[cmd.index("--engine") + 1] == "/app/" + JOB.model(who)
    assert f"{tmp_path}/{JOB.manifest}:/app/{JOB.manifest}:ro" in cmd
    assert f"{tmp_path}/benchmarks:/app/benchmarks:ro" not in cmd
    assert {p.name for p in tmp_path.iterdir()} == {"benchmarks"}
    (tmp_path / "models").mkdir()
    job = replace(JOB, args=("--json", "/app/artefacts/plan.json"))
    assert ops.run(tmp_path, "plan-" + who, job) == 0
    assert f"{tmp_path}/models:/app/models:ro" in seen[-1]
    assert f"{tmp_path}/artefacts:/app/artefacts" in seen[-1]
    assert not (tmp_path / "videos").exists()


def test_missing_measured_assets_still_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(docker, "output", lambda *a, **k: "sha256:test")
    with pytest.raises(ValueError, match="Missing read-only mount"):
        ops.run(tmp_path, "run-tas", JOB)


@pytest.mark.parametrize(
    "op,who", [("build", "trtvideo"), ("build-vstrt", "vstrt"), ("build-tas", "tas")]
)
def test_build_records_the_tag_it_creates(tmp_path, monkeypatch, op, who):
    (tmp_path / "pyproject.toml").write_text('version = "1"\n')
    monkeypatch.setattr(docker, "output", lambda *a, **k: "")
    seen = []

    def build(argv, **kwargs):
        seen.append(argv)
        return CompletedProcess(argv, 0)

    monkeypatch.setattr(docker.subprocess, "run", build)
    assert ops.run(tmp_path, op, JOB) == 0
    (cmd,) = seen
    tag = cmd[cmd.index("-t") + 1]
    assert tag == docker.IMAGES[who] and f"IMAGE_REFERENCE={tag}" in cmd
    if who == "trtvideo":
        assert cmd[cmd.index("--target") + 1] == "benchmark"
    else:
        assert cmd[cmd.index("-f") + 1] == f"benchmarks/docker/{who}.Dockerfile"


@pytest.mark.parametrize("op", ["prepare", "verify"])
def test_asset_operations(tmp_path, commands, op):
    assert ops.run(tmp_path, op, JOB) == 0
    (cmd,) = commands
    assert cmd[cmd.index("benchmarks.scripts.workloads.prepare") + 1 :] == [
        op,
        "--manifest",
        "/app/" + JOB.manifest,
        "--root",
        "/app",
    ]


@pytest.mark.parametrize(
    "op,report",
    [
        ("tensor-quality", "inference-parity.json"),
        ("product-output-parity", "product-output-parity.json"),
        ("quality-gates", "product-output-parity.json"),
    ],
)
def test_quality_operations_write_the_requested_reports(tmp_path, commands, op, report):
    assert ops.run(tmp_path, op, JOB) == 0
    reports = [
        cmd[-1].split("/")[-1] for cmd in commands if "benchmarks.scripts.quality.compare" in cmd
    ]
    assert reports[-1] == report
    assert ("inference-parity.json" in reports) == (op != "product-output-parity")
    assert ("product-output-parity.json" in reports) == (op != "tensor-quality")


@pytest.mark.parametrize(
    "op,module",
    [
        ("profile-nsight", "diagnostics.nsight"),
        ("aggregate-campaign", "campaign.aggregate"),
        ("publish-tuned", "report.publish_tuned"),
        ("publish-diagnostics", "report.publish_diagnostics"),
    ],
)
def test_diagnostic_and_report_operations(tmp_path, commands, op, module):
    job = replace(JOB, source_dir="artefacts/raw", output_dir="artefacts/destination")
    assert ops.run(tmp_path, op, job) == 0
    (cmd,) = commands
    assert f"benchmarks.scripts.{module}" in cmd
    flag = (
        "--output"
        if op.startswith("publish")
        else ("--campaign-dir" if op == "aggregate-campaign" else "--output-dir")
    )
    assert cmd[cmd.index(flag) + 1] == "/app/artefacts/destination"
    assert ("--gpus" in cmd) == (op == "profile-nsight")


@pytest.mark.parametrize(
    "op,entry",
    [
        ("preflight-tas-quality", "run_preflight"),
        ("rank-tuned", "rank_existing_sweep"),
        ("run-tuned-sweep", "run_sweep"),
        ("run-tuned-quality", "run_winner_quality"),
        ("run-tuned-campaign", "run_winner_campaign"),
    ],
)
def test_tuning_operations_forward_selection(tmp_path, monkeypatch, op, entry):
    from benchmarks.scripts.quality import preflight_tas
    from benchmarks.scripts.tuning import workflow

    seen = []

    def invoke(ns):
        seen.append(ns)
        return {"status": "invalid"}

    preflight = op == "preflight-tas-quality"
    monkeypatch.setattr(preflight_tas if preflight else workflow, entry, invoke)
    assert ops.run(tmp_path, op, replace(JOB, resume=True)) == 2
    (ns,) = seen
    assert ns.manifest == tmp_path / JOB.manifest and ns.tas_engine == tmp_path / JOB.tas_engine
    assert ns.variant == JOB.variant and ns.gpu_id == JOB.gpu_id
    if preflight:
        assert isinstance(ns, preflight_tas.PreflightOptions)
        assert ns.output_dir == tmp_path / JOB.directory("tuning") / "tas-preflight"
    else:
        assert isinstance(ns, workflow.TuningOptions) and ns.resume
        assert ns.sweep_dir == tmp_path / JOB.directory("tuning")


def test_verify_matrix_uses_both_variants_and_writes_report(tmp_path, monkeypatch):
    from benchmarks.scripts.tuning import matrix
    from benchmarks.scripts.workloads import manifest

    seen = []

    def verify(*, root, campaign_reports, workload):
        assert workload == {"manifest": tmp_path / JOB.manifest}
        seen.append(campaign_reports)
        return {"status": "valid"}

    monkeypatch.setattr(manifest, "load_manifest", lambda path: {"manifest": path})
    monkeypatch.setattr(matrix, "verify_matrix", verify)
    assert (
        ops.run(tmp_path, "verify-tuned-matrix", replace(JOB, output_dir="artefacts/matrix.json"))
        == 0
    )
    assert seen == [
        {
            variant: tmp_path
            / replace(JOB, variant=variant).directory("tuning")
            / "final-campaign.json"
            for variant in ("720p", "1080p")
        }
    ]
    assert json.loads((tmp_path / "artefacts/matrix.json").read_text()) == {"status": "valid"}
