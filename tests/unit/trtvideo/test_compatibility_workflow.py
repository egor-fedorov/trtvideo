from __future__ import annotations

import json
import os
import shlex
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import onnx
import pytest

from trtvideo.artifacts import locked_directory
from trtvideo.compatibility.evidence import command_evidence
from trtvideo.compatibility.workflow import (
    CompatibilityOptions,
    CompatibilityWorkflowError,
    OnnxContract,
    WorkflowState,
    WorkflowStep,
    _clean_outputs,
    build_plan,
    inspect_onnx_contract,
    run_streaming_command,
    run_workflow,
    workflow_context,
)
from trtvideo.diagnostics.doctor import CheckResult, DoctorReport, check_disk
from trtvideo.models.onnx_preparation import preparation_path
from trtvideo.runtime.build_device import BuildDevice


@pytest.fixture(autouse=True)
def device(monkeypatch):
    selected = BuildDevice("GPU-one", "Test GPU", "8.9", 13000, "11.0")
    monkeypatch.setattr("trtvideo.compatibility.workflow.inspect_build_device", lambda _: selected)
    return selected


def _source(tmp_path: Path, suffix: str) -> Path:
    source = tmp_path / f"model{suffix}"
    source.write_bytes(b"model")
    return source


def _options(tmp_path: Path, *, source_format: str = "checkpoint") -> CompatibilityOptions:
    suffix = ".pth" if source_format == "checkpoint" else ".onnx"
    return CompatibilityOptions(
        source_format=source_format,  # type: ignore[arg-type]
        source_artifact=_source(tmp_path, suffix),
        model_name="2xExample",
        model_source="https://example.test/model",
        model_license="MIT",
        output_dir=tmp_path / "report",
    )


def _static_contract() -> OnnxContract:
    return OnnxContract(
        output_name="output",
        input_name="input",
        input_shape=(1, 3, 480, 640),
        output_shape=(1, 3, 960, 1280),
        scale=2,
    )


def _dynamic_contract(scale: int | None = None) -> OnnxContract:
    return OnnxContract(
        output_name="output",
        input_name="input",
        input_shape=(1, 3, None, None),
        output_shape=(1, 3, None, None),
        scale=scale,
    )


def _doctor() -> DoctorReport:
    return DoctorReport(
        checks=(
            CheckResult("GPU", True, "device 0: Test GPU"),
            CheckResult("Driver", True, "600.1"),
            CheckResult("CUDA", True, "runtime 13.0, driver API 13.0"),
            CheckResult("TensorRT", True, "11.0"),
            CheckResult("NVDEC", True, "libnvcuvid.so.1 available"),
            CheckResult("NVENC", True, "libnvidia-encode.so.1 available"),
            CheckResult("VRAM", True, "20.00 GiB free of 24.00 GiB"),
            CheckResult("Disk", True, "10 GiB free"),
        )
    )


def test_checkpoint_plan_uses_default_fixture_and_complete_pipeline(tmp_path: Path) -> None:
    plan = build_plan(_options(tmp_path))

    assert (plan.width, plan.height, plan.scale) == (1280, 720, None)
    assert [step.key for step in plan.steps] == [
        "doctor",
        "input",
        "export",
        "prepare",
        "engine",
        "smoke",
        "report",
    ]
    assert [step.duration_hint for step in plan.steps] == [
        None,
        None,
        None,
        None,
        "model/GPU-dependent, typically 5-15 minutes",
        None,
        None,
    ]
    input_command = plan.steps[1].command
    assert "--source-cache" in input_command
    assert "--input" not in input_command
    assert "--size" in input_command
    assert input_command[input_command.index("--size") + 1] == "1280x720"
    assert "--scale" not in plan.steps[3].command
    assert plan.paths.source_video not in plan.steps[1].outputs
    report_command = plan.steps[-1].command
    assert report_command[report_command.index("--workflow-state") + 1] == str(plan.paths.state)
    assert report_command[report_command.index("--input-manifest") + 1] == str(
        plan.paths.input_manifest
    )


def test_resume_fingerprint_excludes_volatile_free_vram(tmp_path: Path) -> None:
    plan = build_plan(_options(tmp_path))
    first = workflow_context(plan, _doctor())
    changed_free = DoctorReport(
        checks=tuple(
            CheckResult(check.component, check.passed, "5.00 GiB free of 24.00 GiB")
            if check.component == "VRAM"
            else check
            for check in _doctor().checks
        )
    )

    second = workflow_context(plan, changed_free)

    assert first == second
    assert first["gpu"]["gpu_uuid"] == "GPU-one"


def test_resume_rejects_second_gpu_of_same_model_before_execution(tmp_path, device, monkeypatch):
    options = _options(tmp_path)
    plan = build_plan(options)
    WorkflowState.open(plan.paths.state, context=workflow_context(plan, _doctor()), resume=False)
    monkeypatch.setattr(
        "trtvideo.compatibility.workflow.inspect_build_device",
        lambda _: replace(device, gpu_uuid="GPU-two"),
    )
    with pytest.raises(CompatibilityWorkflowError, match="does not match"):
        run_workflow(
            build_plan(replace(options, resume=True)),
            doctor_runner=lambda **_: _doctor(),
            executor=lambda _: pytest.fail("must not execute on another GPU"),
        )


def test_checkpoint_rejects_manual_scale_before_execution(tmp_path: Path) -> None:
    base = _options(tmp_path)
    options = CompatibilityOptions(**{**base.__dict__, "scale": 2})

    with pytest.raises(CompatibilityWorkflowError, match="scale is inferred"):
        build_plan(options)


def test_plan_rejects_non_public_model_source_before_execution(tmp_path: Path) -> None:
    base = _options(tmp_path)
    options = CompatibilityOptions(**{**base.__dict__, "model_source": "file:///private/model"})

    with pytest.raises(CompatibilityWorkflowError, match=r"public HTTP\(S\) URL"):
        build_plan(options)


def _fake_onnx_model(
    input_shape: tuple[int | None, ...],
    output_shape: tuple[int | None, ...],
    *,
    metadata: dict[str, str] | None = None,
    input_type: int = 1,
    output_type: int = 1,
) -> SimpleNamespace:
    def tensor(name: str, shape: tuple[int | None, ...], element_type: int) -> SimpleNamespace:
        dimensions = [
            SimpleNamespace(dim_value=value or 0, dim_param="dynamic" if value is None else "")
            for value in shape
        ]
        return SimpleNamespace(
            name=name,
            type=SimpleNamespace(
                tensor_type=SimpleNamespace(
                    elem_type=element_type,
                    shape=SimpleNamespace(dim=dimensions),
                )
            ),
        )

    return SimpleNamespace(
        graph=SimpleNamespace(
            input=[tensor("input", input_shape, input_type)],
            output=[tensor("output", output_shape, output_type)],
        ),
        metadata_props=[SimpleNamespace(key=k, value=v) for k, v in (metadata or {}).items()],
    )


def test_inspect_onnx_contract_infers_static_scale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path, ".onnx")
    model = _fake_onnx_model((1, 3, 720, 1280), (1, 3, 1440, 2560))
    monkeypatch.setitem(
        sys.modules,
        "onnx",
        SimpleNamespace(load=lambda path, load_external_data: model),
    )

    contract = inspect_onnx_contract(source)

    assert contract.input_name == "input"
    assert contract.dynamic is False
    assert contract.scale == 2


@pytest.mark.parametrize(
    "metadata",
    [
        {"trtvideo.scale": "4"},
        {"trtvideo.upscale_scale": "4"},
        {"trtvideo.scale": "4", "trtvideo.upscale_scale": "4"},
    ],
)
def test_inspect_onnx_contract_reads_dynamic_scale_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metadata: dict[str, str],
) -> None:
    source = _source(tmp_path, ".onnx")
    model = _fake_onnx_model(
        (1, 3, None, None),
        (1, 3, None, None),
        metadata=metadata,
    )
    monkeypatch.setitem(
        sys.modules,
        "onnx",
        SimpleNamespace(load=lambda path, load_external_data: model),
    )

    contract = inspect_onnx_contract(source)

    assert contract.dynamic is True
    assert contract.scale == 4


@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        ({"trtvideo.scale": "4"}, "shape and scale metadata disagree"),
        ({"trtvideo.scale": "2", "trtvideo.upscale_scale": "4"}, "scale metadata keys disagree"),
        ({"trtvideo.scale": "not-an-integer"}, "trtvideo.scale"),
        ({"trtvideo.scale": "0"}, "positive"),
    ],
)
def test_inspect_onnx_contract_rejects_invalid_scale_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metadata: dict[str, str],
    error: str,
) -> None:
    source = _source(tmp_path, ".onnx")
    model = _fake_onnx_model((1, 3, 720, 1280), (1, 3, 1440, 2560), metadata=metadata)
    monkeypatch.setitem(
        sys.modules,
        "onnx",
        SimpleNamespace(load=lambda path, load_external_data: model),
    )

    with pytest.raises(CompatibilityWorkflowError, match=error):
        inspect_onnx_contract(source)


def test_inspect_onnx_contract_rejects_non_float_bindings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path, ".onnx")
    model = _fake_onnx_model(
        (1, 3, 720, 1280),
        (1, 3, 1440, 2560),
        input_type=2,
    )
    monkeypatch.setitem(
        sys.modules,
        "onnx",
        SimpleNamespace(load=lambda path, load_external_data: model),
    )

    with pytest.raises(CompatibilityWorkflowError, match="FP32 or FP16"):
        inspect_onnx_contract(source)


def test_inspect_onnx_contract_wraps_parser_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path, ".onnx")

    def fail_load(_path, *, load_external_data):
        assert load_external_data is False
        raise RuntimeError("protobuf decode failure")

    monkeypatch.setitem(sys.modules, "onnx", SimpleNamespace(load=fail_load))

    with pytest.raises(CompatibilityWorkflowError, match="Cannot load ONNX"):
        inspect_onnx_contract(source)


def test_static_onnx_uses_graph_resolution_and_skips_preparation(tmp_path: Path) -> None:
    options = _options(tmp_path, source_format="onnx")
    plan = build_plan(options, onnx_inspector=lambda _path: _static_contract())

    assert (plan.width, plan.height, plan.scale) == (640, 480, 2)
    assert [step.key for step in plan.steps] == ["doctor", "input", "engine", "smoke", "report"]
    engine_command = plan.steps[2].command
    assert str(options.source_artifact) in engine_command


def test_engine_build_uses_selected_gpu(tmp_path: Path) -> None:
    base = _options(tmp_path, source_format="onnx")
    options = CompatibilityOptions(**{**base.__dict__, "gpu_id": 3})

    plan = build_plan(options, onnx_inspector=lambda _path: _static_contract())

    engine_command = plan.steps[2].command
    assert engine_command[:3] == ("build-engine", "--gpu-id", "3")


def test_dynamic_onnx_requires_scale_when_metadata_cannot_prove_it(tmp_path: Path) -> None:
    options = _options(tmp_path, source_format="onnx")

    with pytest.raises(CompatibilityWorkflowError, match="pass --scale"):
        build_plan(options, onnx_inspector=lambda _path: _dynamic_contract())


def test_dynamic_onnx_uses_explicit_scale_and_preparation(tmp_path: Path) -> None:
    base = _options(tmp_path, source_format="onnx")
    options = CompatibilityOptions(**{**base.__dict__, "scale": 4, "verbose": True})

    plan = build_plan(options, onnx_inspector=lambda _path: _dynamic_contract())

    assert [step.key for step in plan.steps] == [
        "doctor",
        "input",
        "prepare",
        "engine",
        "smoke",
        "report",
    ]
    prepare = plan.steps[2].command
    assert prepare[prepare.index("--scale") + 1] == "4"
    assert "--verbose" in prepare
    assert "--verbose" in plan.steps[3].command


def test_custom_input_controls_checkpoint_resolution(tmp_path: Path) -> None:
    base = _options(tmp_path)
    custom = tmp_path / "custom.mp4"
    custom.write_bytes(b"video")
    options = CompatibilityOptions(**{**base.__dict__, "input_video": custom})

    plan = build_plan(options, video_probe=lambda path: (1920, 1080))

    assert (plan.width, plan.height) == (1920, 1080)
    assert plan.steps[1].command[plan.steps[1].command.index("--input") + 1] == str(custom)


def test_static_onnx_rejects_mismatched_custom_input(tmp_path: Path) -> None:
    base = _options(tmp_path, source_format="onnx")
    custom = tmp_path / "custom.mp4"
    custom.write_bytes(b"video")
    options = CompatibilityOptions(**{**base.__dict__, "input_video": custom})

    with pytest.raises(CompatibilityWorkflowError, match="does not match"):
        build_plan(
            options,
            onnx_inspector=lambda _path: _static_contract(),
            video_probe=lambda _path: (1280, 720),
        )


def test_checkpoint_rejects_odd_custom_input_dimensions(tmp_path: Path) -> None:
    base = _options(tmp_path)
    custom = tmp_path / "custom.mp4"
    custom.write_bytes(b"video")
    options = CompatibilityOptions(**{**base.__dict__, "input_video": custom})

    with pytest.raises(CompatibilityWorkflowError, match="must be even"):
        build_plan(options, video_probe=lambda _path: (1279, 720))


def test_dry_run_has_no_filesystem_or_gpu_side_effects(tmp_path: Path) -> None:
    options = replace(_options(tmp_path), output_dir=tmp_path / "a/b/report", dry_run=True)
    plan = build_plan(options)

    run_workflow(
        plan,
        doctor_runner=lambda **_kwargs: pytest.fail("doctor must not run"),
        executor=lambda _command: pytest.fail("commands must not run"),
    )

    assert not (tmp_path / "a").exists()


def test_floating_image_rejected_before_doctor_or_build(tmp_path, monkeypatch):
    monkeypatch.setenv("TRTVIDEO_IMAGE_REF", "trtvideo:latest")
    plan = build_plan(_options(tmp_path))
    with pytest.raises(CompatibilityWorkflowError, match="floating tag"):
        run_workflow(plan, doctor_runner=lambda **_: pytest.fail("doctor must not run"))
    assert not plan.paths.root.exists()


def test_streaming_executor_emits_deterministic_heartbeat() -> None:
    class Process:
        calls = 0

        def wait(self, *, timeout: float) -> int:
            assert timeout == 30
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired(("slow",), timeout)
            return 0

    times = iter((10.0, 41.0))
    lines: list[str] = []

    run_streaming_command(
        ("slow",),
        heartbeat_interval=30,
        clock=lambda: next(times),
        popen_factory=lambda _command: Process(),
        emit=lines.append,
    )

    assert lines == ["  still running; elapsed 31s"]


def _artifact_executor(plan, executed: list[str]):
    by_command = {step.command: step for step in plan.steps[1:]}

    def execute(command) -> None:
        step = by_command[tuple(command)]
        executed.append(step.key)
        for output in step.outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.suffix == ".onnx":
                onnx.save(
                    onnx.helper.make_model(onnx.helper.make_graph([], step.key, [], [])), output
                )
            else:
                output.write_bytes(f"{step.key}:{output.name}".encode())

    return execute


def _disk_doctor(*, gpu_id, disk_path):
    return DoctorReport((check_disk(disk_path),))


def test_nested_workspace_checks_existing_parent_then_resumes(tmp_path, capsys):
    options = replace(_options(tmp_path), output_dir=tmp_path / "a/b/report")
    plan = build_plan(options)
    executed = []
    run_workflow(plan, doctor_runner=_disk_doctor, executor=_artifact_executor(plan, executed))
    assert executed == [step.key for step in plan.steps[1:]]
    assert f" at {tmp_path}\n" in capsys.readouterr().err
    before = plan.paths.state.read_bytes()
    resumed = build_plan(replace(options, resume=True))
    run_workflow(
        resumed, doctor_runner=_disk_doctor, executor=lambda _: pytest.fail("must reuse artifacts")
    )
    assert f" at {options.output_dir}\n" in capsys.readouterr().err
    assert plan.paths.state.read_bytes() == before


@pytest.mark.parametrize("suffix", ["", "b/report"])
def test_workspace_rejects_file_in_output_path(tmp_path, capsys, suffix):
    file = tmp_path / "a"
    file.write_bytes(b"keep")
    plan = build_plan(replace(_options(tmp_path), output_dir=file / suffix))
    with pytest.raises(CompatibilityWorkflowError, match="doctor did not pass"):
        run_workflow(plan, doctor_runner=_disk_doctor, executor=lambda _: pytest.fail())
    assert f"not a directory: {file}" in capsys.readouterr().err
    assert file.read_bytes() == b"keep"


@pytest.mark.parametrize("resume", [False, True])
def test_nested_workspace_rejects_unrelated_contents(tmp_path, resume):
    root = tmp_path / "a/b/report"
    root.mkdir(parents=True)
    existing = root / "commands.txt"
    existing.write_bytes(b"keep")
    plan = build_plan(replace(_options(tmp_path), output_dir=root, resume=resume))
    error = "Resume state does not exist" if resume else "Output directory is not empty"
    with pytest.raises(CompatibilityWorkflowError, match=error):
        run_workflow(plan, doctor_runner=_disk_doctor, executor=lambda _: pytest.fail())
    assert list(root.iterdir()) == [existing] and existing.read_bytes() == b"keep"


def test_nested_workspace_reports_late_write_failure(tmp_path, monkeypatch):
    root = tmp_path / "a/b/report"
    plan = build_plan(replace(_options(tmp_path), output_dir=root))
    mkdir = Path.mkdir

    def deny(path, *args, **kwargs):
        if path == root:
            raise PermissionError(f"Permission denied: {path}")
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", deny)
    with pytest.raises(CompatibilityWorkflowError, match="Permission denied"):
        run_workflow(plan, doctor_runner=_disk_doctor, executor=lambda _: pytest.fail())
    assert not (tmp_path / "a").exists()


def test_resume_refuses_busy_workspace_and_leaves_report_lock_available(tmp_path):
    options = replace(_options(tmp_path), output_dir=tmp_path / "a/b/report")
    plan = build_plan(options)
    resumed = build_plan(replace(options, resume=True))
    write = _artifact_executor(plan, [])

    def resume():
        run_workflow(resumed, doctor_runner=_disk_doctor, executor=lambda _: pytest.fail())

    def execute(command):
        if command in (plan.steps[1].command, plan.steps[-1].command):
            before = plan.paths.state.read_bytes()
            with pytest.raises(CompatibilityWorkflowError, match="Another process"):
                resume()
            assert plan.paths.state.read_bytes() == before
        if command == plan.steps[-1].command:
            # The compatibility-report subprocess locks the root when publishing.
            with locked_directory(plan.paths.root, wait=False):
                write(command)
        else:
            write(command)

    run_workflow(plan, doctor_runner=_disk_doctor, executor=execute)
    with (
        locked_directory(plan.paths.root),
        pytest.raises(CompatibilityWorkflowError, match="Another process"),
    ):
        resume()
    resume()


@pytest.mark.parametrize(
    ("home", "source_format", "contract"),
    [
        ("home/alice", "checkpoint", None),
        ("Users/alice", "onnx", _static_contract()),
        ("root", "onnx", _dynamic_contract(4)),
    ],
)
def test_public_commands_use_portable_paths_but_execute_original_plan(
    tmp_path, home, source_format, contract
):
    private = tmp_path / home / "private project"
    private.mkdir(parents=True)
    options = _options(private, source_format=source_format)
    source = options.source_artifact.rename(
        private / ("it's my model" + options.source_artifact.suffix)
    )
    if source_format == "onnx":
        onnx.save(onnx.helper.make_model(onnx.helper.make_graph([], "graph", [], [])), source)
    video = private / "my clip.mp4"
    video.write_bytes(b"custom input")
    plan = build_plan(
        replace(options, source_artifact=source, input_video=video, verbose=True),
        onnx_inspector=lambda _: contract,
        video_probe=lambda _: (640, 480),
    )
    run_workflow(plan, doctor_runner=lambda **_: _doctor(), executor=_artifact_executor(plan, []))

    log = command_evidence(plan.paths.commands)
    assert str(tmp_path) not in log and "private project" not in log
    commands = [shlex.split(line) for line in log.splitlines()]
    assert len(commands) == len(plan.steps) - 1
    published_source = str(Path("models") / source.name)
    assert any(published_source in argv for argv in commands)
    assert "videos/my clip.mp4" in commands[1]
    assert (
        commands[-1][commands[-1].index("--engine") + 1]
        == "compatibility-report/engine/model.engine"
    )
    assert commands[-1][-1] == "--verbose"
    if contract and contract.dynamic:
        prepare = next(argv for argv in commands if argv[0] == "prepare-onnx")
        assert prepare[prepare.index("--scale") + 1] == "4"
    actual = json.loads(plan.paths.state.read_text())["context"]["commands"]
    assert actual == [list(step.command) for step in plan.steps]
    assert any(str(source) in argv for argv in actual) and str(video) in actual[1]


@pytest.mark.parametrize("dry_run", [True, False])
def test_sensitive_public_filename_is_rejected_before_doctor(tmp_path, dry_run):
    options = _options(tmp_path)
    source = options.source_artifact.rename(tmp_path / "secret=example.pth")
    plan = build_plan(replace(options, source_artifact=source, dry_run=dry_run))
    with pytest.raises(CompatibilityWorkflowError, match="inline credential"):
        run_workflow(plan, doctor_runner=lambda **_: pytest.fail("doctor must not run"))
    assert not options.output_dir.exists()


def test_resume_refreshes_old_public_report_without_rerunning_gpu_steps(tmp_path):
    options = _options(tmp_path)
    plan = build_plan(options)
    executed: list[str] = []
    executor = _artifact_executor(plan, executed)
    run_workflow(plan, doctor_runner=lambda **_: _doctor(), executor=executor)

    # Older journals bound the two reports, but not the command log embedded in them.
    state = json.loads(plan.paths.state.read_text())
    report = state["completed_steps"][-1]
    report["artifacts"] = [a for a in report["artifacts"] if a["path"] != "commands.txt"]
    plan.paths.state.write_text(json.dumps(state))
    plan.paths.commands.write_text("export-onnx --model_path /home/alice/model.pth")

    resumed = build_plan(replace(options, resume=True))
    for expected in (["report"], []):
        executed.clear()
        run_workflow(resumed, doctor_runner=lambda **_: _doctor(), executor=executor)
        assert executed == expected
        assert "models/model.pth" in command_evidence(plan.paths.commands)


def test_resume_skips_valid_steps_and_reruns_changed_artifact_chain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRTVIDEO_IMAGE_REF", "trtvideo:model-tools")
    base = _options(tmp_path)
    plan = build_plan(base)
    first: list[str] = []
    run_workflow(
        plan, doctor_runner=lambda **_kwargs: _doctor(), executor=_artifact_executor(plan, first)
    )
    assert first == ["input", "export", "prepare", "engine", "smoke", "report"]

    resumed_options = CompatibilityOptions(**{**base.__dict__, "resume": True})
    resumed_plan = build_plan(resumed_options)
    second: list[str] = []
    run_workflow(
        resumed_plan,
        doctor_runner=lambda **_kwargs: _doctor(),
        executor=_artifact_executor(resumed_plan, second),
    )
    assert second == []

    resumed_plan.paths.input_video.write_bytes(b"changed")
    third: list[str] = []
    run_workflow(
        resumed_plan,
        doctor_runner=lambda **_kwargs: _doctor(),
        executor=_artifact_executor(resumed_plan, third),
    )
    assert third == ["input", "export", "prepare", "engine", "smoke", "report"]


def test_resume_refuses_changed_external_source_before_any_command(
    tmp_path: Path, make_weighted_onnx
) -> None:
    from onnx.tools import update_model_dims

    from trtvideo.cli.prepare_onnx import save_static_variant

    base = replace(_options(tmp_path, source_format="onnx"), scale=1)
    source = make_weighted_onnx(base.source_artifact, external=True, dynamic=True)
    original_graph = source.read_bytes()

    def fresh(options) -> tuple[float, list[str]]:
        plan = build_plan(options)
        executed: list[str] = []
        write_outputs = _artifact_executor(plan, executed)

        def execute(command) -> None:
            write_outputs(command)
            if command[0] == "prepare-onnx":
                save_static_variant(
                    onnx_module=onnx,
                    update_model_dims_module=update_model_dims,
                    source_path=str(source),
                    output_path=str(plan.paths.prepared_onnx),
                    inp_name="input",
                    out_name="output",
                    input_h=720,
                    input_w=1280,
                    scale=1,
                )

        run_workflow(plan, doctor_runner=lambda **_: _doctor(), executor=execute)
        gain = onnx.load(plan.paths.prepared_onnx).graph.initializer[0]
        return struct.unpack("<f", gain.raw_data)[0], executed

    assert fresh(base)[0] == 0.5
    assert fresh(replace(base, resume=True)) == (0.5, [])
    plan = build_plan(replace(base, resume=True))
    journal = plan.paths.state.read_bytes()
    prepared = plan.paths.prepared_onnx.read_bytes()
    weights = tmp_path / "weights.bin"
    stat = weights.stat()
    weights.write_bytes(struct.pack("<f", 0.75))
    os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert source.read_bytes() == original_graph
    with pytest.raises(CompatibilityWorkflowError, match="new --output-dir"):
        run_workflow(plan, doctor_runner=lambda **_: _doctor(), executor=lambda _: pytest.fail())
    assert plan.paths.state.read_bytes() == journal
    assert plan.paths.prepared_onnx.read_bytes() == prepared
    assert fresh(replace(base, output_dir=tmp_path / "fresh"))[0] == 0.75


@pytest.mark.parametrize("missing", [True, False])
def test_resume_repeats_prepare_if_generated_external_weights_changed(
    tmp_path: Path, make_weighted_onnx, missing: bool
) -> None:
    base = _options(tmp_path)
    plan = build_plan(base)
    executed: list[str] = []
    write_outputs = _artifact_executor(plan, executed)

    def execute(command) -> None:
        write_outputs(command)
        if command[0] == "prepare-onnx":
            make_weighted_onnx(plan.paths.prepared_onnx, external=True)

    run_workflow(plan, doctor_runner=lambda **_: _doctor(), executor=execute)
    weights = plan.paths.onnx_dir / "weights.bin"
    if missing:
        weights.unlink()
    else:
        weights.write_bytes(struct.pack("<f", 0.75))
    executed.clear()
    run_workflow(
        build_plan(replace(base, resume=True)),
        doctor_runner=lambda **_: _doctor(),
        executor=execute,
    )
    assert executed == ["prepare", "engine", "smoke", "report"]


def test_resume_rejects_pre_bundle_journal_without_modifying_it(tmp_path: Path) -> None:
    path = tmp_path / "compatibility.state.json"
    path.write_text('{"schema_version":1}', encoding="utf-8")
    with pytest.raises(CompatibilityWorkflowError, match="new --output-dir"):
        WorkflowState.open(path, context={}, resume=True)
    assert path.read_text(encoding="utf-8") == '{"schema_version":1}'


def test_missing_preparation_receipt_resumes_without_reexporting_checkpoint(tmp_path):
    base = _options(tmp_path)
    plan = build_plan(base)
    executed: list[str] = []
    execute = _artifact_executor(plan, executed)
    run_workflow(plan, doctor_runner=lambda **_: _doctor(), executor=execute)
    preparation_path(plan.paths.prepared_onnx).unlink()
    executed.clear()
    run_workflow(
        build_plan(replace(base, resume=True)),
        doctor_runner=lambda **_: _doctor(),
        executor=execute,
    )
    assert executed == ["prepare", "engine", "smoke", "report"]


def test_failed_step_is_not_recorded_and_partial_outputs_are_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRTVIDEO_IMAGE_REF", "trtvideo:model-tools")
    plan = build_plan(_options(tmp_path))
    input_step = plan.steps[1]

    def fail(command) -> None:
        assert tuple(command) == input_step.command
        for output in input_step.outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"partial")
        raise CompatibilityWorkflowError("interrupted")

    with pytest.raises(CompatibilityWorkflowError, match="interrupted"):
        run_workflow(plan, doctor_runner=lambda **_kwargs: _doctor(), executor=fail)

    state = WorkflowState.open(
        plan.paths.state,
        context=workflow_context(plan, _doctor()),
        resume=True,
    )
    assert state.completed_keys == ()
    assert all(not output.exists() for output in input_step.outputs)


def test_invalid_final_report_is_retained_for_diagnosis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRTVIDEO_IMAGE_REF", "trtvideo:model-tools")
    plan = build_plan(_options(tmp_path))
    report_step = plan.steps[-1]
    executed: list[str] = []
    successful_executor = _artifact_executor(plan, executed)

    def fail_report(command) -> None:
        if tuple(command) != report_step.command:
            successful_executor(command)
            return
        for output in report_step.outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"invalid diagnostic")
        raise CompatibilityWorkflowError("report invalid")

    with pytest.raises(CompatibilityWorkflowError, match="report invalid"):
        run_workflow(
            plan,
            doctor_runner=lambda **_kwargs: _doctor(),
            executor=fail_report,
        )

    assert all(output.read_bytes() == b"invalid diagnostic" for output in report_step.outputs)
    state = WorkflowState.open(
        plan.paths.state,
        context=workflow_context(plan, _doctor()),
        resume=True,
    )
    assert state.completed_keys == ("input", "export", "prepare", "engine", "smoke")


def test_resume_rejects_changed_context(tmp_path: Path) -> None:
    path = tmp_path / "report" / "compatibility.state.json"
    state = WorkflowState.open(path, context={"gpu": "first"}, resume=False)
    assert state.completed_keys == ()

    with pytest.raises(CompatibilityWorkflowError, match="does not match"):
        WorkflowState.open(path, context={"gpu": "second"}, resume=True)


def test_output_cleanup_refuses_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "report"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    victim = outside / "victim.mp4"
    victim.write_bytes(b"keep")
    (root / "media").symlink_to(outside, target_is_directory=True)
    step = WorkflowStep(
        key="smoke",
        command_name="trtvideo",
        duration_hint="test",
        command=("trtvideo",),
        outputs=(root / "media" / "victim.mp4",),
    )

    with pytest.raises(CompatibilityWorkflowError, match="unsafe path"):
        _clean_outputs(step, root)

    assert victim.read_bytes() == b"keep"
