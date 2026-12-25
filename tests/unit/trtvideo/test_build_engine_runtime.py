"""TensorRT builder control flow with no native imports or GPU allocation."""

import json
import sys
from enum import IntEnum
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trtvideo.cli import build_engine
from trtvideo.compatibility.evidence import CompatibilityEvidenceError, engine_evidence
from trtvideo.runtime.build_device import BuildDevice


class Severity(IntEnum):
    ERROR = 1
    WARNING = 2
    INFO = 3
    VERBOSE = 4


@pytest.fixture
def native(monkeypatch, tmp_path, make_weighted_onnx):
    input_tensor = SimpleNamespace(name="input", shape=(1, 3, 8, 8), dtype="float32")
    output_tensor = SimpleNamespace(name="output", shape=(1, 3, 16, 16), dtype="float32")
    network = SimpleNamespace(
        num_inputs=1,
        num_outputs=1,
        get_input=Mock(return_value=input_tensor),
        get_output=Mock(return_value=output_tensor),
    )
    cache = SimpleNamespace(serialize=Mock(return_value=b"saved cache"))
    config = SimpleNamespace(
        create_timing_cache=Mock(return_value=cache),
        set_timing_cache=Mock(return_value=True),
        get_timing_cache=Mock(return_value=cache),
        set_memory_pool_limit=Mock(),
        get_memory_pool_limit=Mock(return_value=8 << 30),
        add_optimization_profile=Mock(return_value=0),
        builder_optimization_level=0,
    )
    profile = SimpleNamespace(set_shape=Mock(return_value=None))
    builder = SimpleNamespace(
        create_network=Mock(return_value=network),
        create_builder_config=Mock(return_value=config),
        create_optimization_profile=Mock(return_value=profile),
        build_serialized_network=Mock(return_value=b"serialized engine"),
    )
    parser = SimpleNamespace(
        parse_from_file=Mock(return_value=True),
        num_errors=1,
        get_error=Mock(return_value="invalid ONNX"),
    )
    trt = SimpleNamespace(
        __version__="test",
        ILogger=object,
        Logger=Severity,
        Builder=Mock(return_value=builder),
        OnnxParser=Mock(return_value=parser),
        DataType=SimpleNamespace(FLOAT="float32", HALF="float16"),
        MemoryPoolType=SimpleNamespace(WORKSPACE=0),
    )
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    monkeypatch.setattr(build_engine, "TRT_LOGGER", None)
    monkeypatch.setattr(build_engine, "infer_onnx_precision", lambda path: "fp16")
    monkeypatch.setattr(
        build_engine,
        "inspect_build_device",
        lambda *a, **kw: BuildDevice("GPU-A", "test", "8.9", 13050, "test"),
    )
    source = make_weighted_onnx(tmp_path / "model.onnx")
    cache_path = tmp_path / "timing.cache"
    cache_path.write_bytes(b"previous cache")
    return SimpleNamespace(
        trt=trt,
        builder=builder,
        network=network,
        config=config,
        profile=profile,
        parser=parser,
        cache=cache,
        source=source,
        input=input_tensor,
        engine_path=tmp_path / "model.engine",
        cache_path=cache_path,
        manifest_path=tmp_path / "model.engine.json",
    )


def run_build(native, *, dynamic=False, timing_cache=True, color_domains=(), quiet=False):
    shapes = {}
    if dynamic:
        native.input.shape = (-1, 3, -1, -1)
        shapes = {
            "min_shape": ("input", (1, 3, 4, 4)),
            "opt_shape": ("input", (1, 3, 8, 8)),
            "max_shape": ("input", (1, 3, 16, 16)),
        }
    return build_engine.build_engine(
        str(native.source),
        str(native.engine_path),
        **shapes,
        timing_cache_path=str(native.cache_path) if timing_cache else None,
        manifest_path=str(native.manifest_path),
        color_domains=color_domains,
        quiet=quiet,
    )


def test_builder_rejects_parsed_shape_disagreeing_with_preparation(native, monkeypatch):
    monkeypatch.setattr(
        build_engine, "read_preparation", lambda *_: {"scale": 1, "width": 8, "height": 8}
    )
    with pytest.raises(ValueError, match="TensorRT dimensions.*disagree"):
        run_build(native)
    native.builder.build_serialized_network.assert_not_called()
    assert not native.engine_path.exists()


@pytest.mark.parametrize("dynamic", [False, True])
def test_builder_writes_engine_cache_and_unchanged_manifest_contract(native, dynamic) -> None:
    assert run_build(native, dynamic=dynamic)
    assert native.engine_path.read_bytes() == b"serialized engine"
    assert native.cache_path.read_bytes() == b"saved cache"
    native.parser.parse_from_file.assert_called_once_with(str(native.source))
    native.config.create_timing_cache.assert_called_once_with(b"")
    native.config.set_timing_cache.assert_called_once_with(native.cache, False)
    native.config.set_memory_pool_limit.assert_called_once_with(0, 8 << 30)
    assert native.config.builder_optimization_level == 5
    native.builder.build_serialized_network.assert_called_once_with(native.network, native.config)
    manifest = json.loads(native.manifest_path.read_text())
    assert manifest["precision"] == "fp16"
    assert manifest["io_precision"] == "fp32"
    assert manifest["builder_flags"] == []
    assert manifest["builder_optimization_level"] == 5
    assert manifest["workspace_limit_bytes"] == 8 << 30
    assert manifest["engine_sha256"] == build_engine.sha256_file(native.engine_path)
    assert manifest["model_sha256"] == build_engine.sha256_file(native.source)
    if dynamic:
        native.profile.set_shape.assert_called_once_with(
            "input",
            (1, 3, 4, 4),
            (1, 3, 8, 8),
            (1, 3, 16, 16),
        )
        native.config.add_optimization_profile.assert_called_once_with(native.profile)
        assert manifest["input_profile"]["opt"] == [1, 3, 8, 8]
    else:
        native.builder.create_optimization_profile.assert_not_called()
        assert manifest["input_profile"] is None


@pytest.mark.parametrize("domains", [(), ("sdr",), ("sdr", "bt2020-hlg")])
def test_sdr_compatibility_reads_builder_color_contract(native, domains):
    assert run_build(native, color_domains=domains)
    manifest = json.loads(native.manifest_path.read_text())
    evidence, _spec = engine_evidence(native.engine_path)
    assert evidence["preprocess"] == manifest["preprocess_version"]
    assert evidence["postprocess"] == manifest["postprocess_version"]
    assert evidence.get("model_color_domains") == manifest.get("model_color_domains")


def test_sdr_compatibility_rejects_hdr_only_builder_output(native):
    assert run_build(native, color_domains=("bt2020-pq",))
    with pytest.raises(CompatibilityEvidenceError, match="SDR"):
        engine_evidence(native.engine_path)


@pytest.mark.parametrize(
    ("owner", "method", "failure", "message", "compiled"),
    [
        ("builder", "create_network", None, "create TensorRT network", False),
        ("parser", "parse_from_file", False, "ONNX Parse Error", False),
        ("builder", "create_builder_config", None, "builder config", False),
        ("network", "get_input", None, "input and an output", False),
        ("network", "get_output", None, "input and an output", False),
        ("builder", "create_optimization_profile", None, "create TensorRT optimization", False),
        ("config", "add_optimization_profile", -1, "rejected the optimization profile", False),
        ("builder", "build_serialized_network", None, "Compilation failed", True),
    ],
)
def test_builder_reports_native_failures_without_publishing_a_manifest(
    native,
    capsys,
    owner,
    method,
    failure,
    message,
    compiled,
) -> None:
    getattr(getattr(native, owner), method).return_value = failure
    assert not run_build(native, dynamic=True)
    captured = capsys.readouterr()
    assert message in captured.err and message not in captured.out
    assert not native.manifest_path.exists()
    assert native.cache_path.read_bytes() == b"previous cache"
    assert native.builder.build_serialized_network.called is compiled
    if not compiled:
        assert not native.engine_path.exists()


@pytest.mark.parametrize(("inputs", "outputs"), [(0, 1), (2, 1), (1, 0), (1, 2)])
def test_unsupported_io_count_stops_before_builder_config(native, capsys, inputs, outputs):
    native.network.num_inputs, native.network.num_outputs = inputs, outputs
    assert not run_build(native)
    assert f"inputs={inputs}, outputs={outputs}" in capsys.readouterr().err
    native.builder.create_builder_config.assert_not_called()
    native.builder.build_serialized_network.assert_not_called()
    assert native.cache_path.read_bytes() == b"previous cache"
    assert not native.engine_path.exists()
    assert not native.manifest_path.exists()


def test_failed_parse_without_native_error_details_still_reports_failure(native, capsys):
    native.parser.parse_from_file.return_value = False
    native.parser.num_errors = 0
    assert not run_build(native)
    assert "could not parse the ONNX graph" in capsys.readouterr().err


def test_dynamic_input_explains_the_static_video_path_before_compilation(native, capsys):
    native.input.shape = (1, 3, -1, -1)
    assert not run_build(native)
    message = capsys.readouterr().err
    assert "requires static shapes" in message and "prepare-onnx" in message
    assert "another TensorRT consumer" in message
    native.builder.build_serialized_network.assert_not_called()
    assert not native.engine_path.exists()


def test_explicit_dynamic_profile_warns_but_remains_buildable(native, capsys):
    assert run_build(native, dynamic=True)
    assert "requires static shapes" in capsys.readouterr().err
    native.builder.build_serialized_network.assert_called_once()


def test_builder_reports_native_profile_shape_rejection(native, capsys) -> None:
    native.profile.set_shape.side_effect = ValueError("fixed axis mismatch")
    assert not run_build(native, dynamic=True)
    assert "fixed axis mismatch" in capsys.readouterr().err
    native.config.add_optimization_profile.assert_not_called()
    native.builder.build_serialized_network.assert_not_called()


def test_builder_without_cache_does_not_call_cache_api(native) -> None:
    assert run_build(native, timing_cache=False)
    native.config.create_timing_cache.assert_not_called()
    native.config.set_timing_cache.assert_not_called()
    native.config.get_timing_cache.assert_not_called()


def test_builder_creates_cache_when_no_file_exists(native) -> None:
    native.cache_path.unlink()
    assert run_build(native)
    native.config.create_timing_cache.assert_called_once_with(b"")


@pytest.mark.parametrize("level", [0, 3])
def test_cli_applies_and_records_builder_settings(native, level):
    native.config.get_memory_pool_limit.return_value = 1 << 30
    build_engine.main(
        [
            str(native.source),
            "-o",
            str(native.engine_path),
            "--opt-level",
            str(level),
            "--workspace-gib",
            "1",
        ]
    )
    native.config.set_memory_pool_limit.assert_called_once_with(0, 1 << 30)
    assert native.config.builder_optimization_level == level
    manifest = json.loads(native.engine_path.with_suffix(".engine.json").read_text())
    assert manifest["builder_optimization_level"] == level
    assert manifest["workspace_limit_bytes"] == 1 << 30


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--opt-level", "-1"),
        ("--opt-level", "6"),
        ("--workspace-gib", "0"),
        ("--workspace-gib", "-1"),
        ("--workspace-gib", "1.5"),
        ("--workspace-gib", str(1 << 34)),
    ],
)
def test_bad_builder_option_is_rejected_before_loading_model(flag, value, capsys):
    with pytest.raises(SystemExit) as exc:
        build_engine.main(["missing.onnx", flag, value])
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err


def test_rejected_workspace_limit_does_not_publish_engine(native):
    native.config.get_memory_pool_limit.return_value = 1
    with pytest.raises(ValueError, match="did not apply --workspace-gib"):
        run_build(native)
    native.builder.build_serialized_network.assert_not_called()
    assert not native.manifest_path.exists()


def test_logger_is_cached_and_cli_propagates_build_failure(native, monkeypatch, capsys) -> None:
    logger = build_engine._load_tensorrt()
    assert build_engine._load_tensorrt() is logger

    def fail_parse(_path):
        logger.log(Severity.INFO, "parsing")
        logger.log(Severity.ERROR, "native parse failure")
        return False

    native.parser.parse_from_file.side_effect = fail_parse
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build-engine",
            str(native.source),
            "-o",
            str(native.engine_path),
            "--quiet",
        ],
    )
    with pytest.raises(SystemExit) as error:
        build_engine.main()
    assert error.value.code == 1
    native.trt.OnnxParser.assert_called_once_with(native.network, logger)
    captured = capsys.readouterr()
    assert not captured.out and "parsing" not in captured.err
    assert "could not parse" in captured.err
    assert "native parse failure" in captured.err and "invalid ONNX" in captured.err


def test_each_build_sets_native_verbosity_even_with_a_cached_logger(native, capsys):
    def create_builder(logger):
        logger.log(Severity.VERBOSE, "verbose tactics")
        logger.log(Severity.INFO, "native progress")
        logger.log(Severity.WARNING, "native warning")
        return native.builder

    native.trt.Builder.side_effect = create_builder
    build_engine.main([str(native.source), "--verbose"])
    assert "verbose tactics" in capsys.readouterr().out

    assert run_build(native, quiet=True)
    quiet = capsys.readouterr()
    assert not quiet.out
    assert "native warning" in quiet.err and "native progress" not in quiet.err

    assert run_build(native)
    normal = capsys.readouterr()
    assert "native progress" in normal.out and "verbose tactics" not in normal.out
    assert "native warning" in normal.err


def test_quiet_engine_build_still_writes_engine_and_timing_cache(native, capsys):
    cache = native.engine_path.with_suffix(".cache")
    manifest = native.engine_path.with_suffix(".custom.json")
    build_engine.main(
        [
            str(native.source),
            "-o",
            str(native.engine_path),
            "--quiet",
            "--timing-cache",
            str(cache),
            "--manifest",
            str(manifest),
        ]
    )
    assert native.engine_path.is_file() and cache.is_file()
    assert json.loads(manifest.read_text())["engine_sha256"] == build_engine.sha256_file(
        native.engine_path
    )
    assert not capsys.readouterr().out
