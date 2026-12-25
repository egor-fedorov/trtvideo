from __future__ import annotations

import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

from trtvideo.cli import build_engine, prepare_onnx
from trtvideo.cli.export_onnx import (
    PIXEL_UNSHUFFLE_TRANSPOSE_PERMUTATION,
    _validate_channel_major_unshuffle_graph,
    build_parser,
    export_filename_for_target,
)
from trtvideo.cli.prepare_onnx import (
    ONNXPrecision,
    convert_to_mixed_precision,
    output_path_for_variant,
    parse_size,
)
from trtvideo.models.onnx_bundle import OnnxBundleError, inspect_onnx_bundle
from trtvideo.models.onnx_preparation import preparation_path, read_preparation


@pytest.mark.parametrize("output_option", ["--output-dir", "--output_dir"])
def test_preparation_records_each_target_from_original_bundle(
    tmp_path, make_weighted_onnx, monkeypatch, output_option
):
    source = make_weighted_onnx(tmp_path / "source.onnx", external=True, dynamic=True)
    output = tmp_path / "prepared"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare-onnx",
            str(source),
            "--scale",
            "1",
            "--size",
            "32x32",
            "--size",
            "64x48",
            output_option,
            str(output),
        ],
    )
    prepare_onnx.main()
    before = inspect_onnx_bundle(source).identity()
    for width, height in ((32, 32), (64, 48)):
        graph = output / f"source_{width}x{height}.onnx"
        record = read_preparation(graph, inspect_onnx_bundle(graph).identity())
        assert record["source"] == before
        assert (record["width"], record["height"], record["scale"]) == (width, height, 1)
        assert record["precision"] == "fp32"
        assert record["source"]["external_file_count"] == 1
        assert record["output"]["external_file_count"] == 0
    make_weighted_onnx(graph, weight=0.75)
    monkeypatch.setattr(
        build_engine, "_load_tensorrt", lambda: pytest.fail("must not start builder")
    )
    with pytest.raises(OnnxBundleError, match="rerun prepare-onnx"):
        build_engine.build_engine(str(graph), str(tmp_path / "model.engine"))


def test_failed_conversion_preserves_previous_graph_and_receipt(
    tmp_path, make_weighted_onnx, monkeypatch
):
    source = make_weighted_onnx(tmp_path / "source.onnx")
    output = tmp_path / "source_fp16.onnx"
    output.write_bytes(b"previous graph")
    preparation_path(output).write_bytes(b"previous receipt")
    monkeypatch.setattr(prepare_onnx, "_fp16_converter", lambda: None)
    monkeypatch.setattr("trtvideo.models.onnx_preparation.current_fp16_converter", lambda: {})
    monkeypatch.setattr(
        sys,
        "argv",
        ["prepare-onnx", str(source), "--output_dir", str(tmp_path), "--precision", "fp16"],
    )

    def fail(src, out):
        Path(out).write_bytes(b"partial output")
        raise RuntimeError("conversion failed")

    monkeypatch.setattr(prepare_onnx, "convert_to_mixed_precision", fail)
    with pytest.raises(RuntimeError, match="conversion failed"):
        prepare_onnx.main()
    assert output.read_bytes() == b"previous graph"
    assert preparation_path(output).read_bytes() == b"previous receipt"
    assert not list(tmp_path.glob(".trtvideo-*"))


def test_missing_fp16_converter_fails_before_reading_graph_or_creating_output(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"this is not even an ONNX graph")
    monkeypatch.setitem(sys.modules, "onnxconverter_common", None)
    with pytest.raises(SystemExit, match=r"trtvideo\[export\].*model-tools"):
        prepare_onnx.main(
            [str(source), "--output-dir", str(tmp_path / "out"), "--precision", "fp16"]
        )
    assert not (tmp_path / "out").exists()


def test_concurrent_dynamic_conversions_keep_each_graph_bound_to_its_source(
    tmp_path, make_weighted_onnx, monkeypatch
):
    from trtvideo.models import onnx_preparation

    sources = []
    for i in range(2):
        directory = tmp_path / str(i)
        directory.mkdir()
        sources.append(make_weighted_onnx(directory / "same.onnx", weight=i + 1.0, dynamic=True))
    monkeypatch.setattr(prepare_onnx, "_fp16_converter", lambda: None)
    monkeypatch.setattr(
        onnx_preparation,
        "current_fp16_converter",
        lambda: dict(policy_version=1, onnx="1", onnxconverter_common="1", keep_io_types=True),
    )
    rendezvous = Barrier(2)
    intermediate = {}

    def convert(src, out):
        rendezvous.wait(timeout=10)
        data = Path(src).read_bytes()
        intermediate[Path(src)] = data
        Path(out).write_bytes(data)

    monkeypatch.setattr(prepare_onnx, "convert_to_mixed_precision", convert)
    directory = tmp_path / "out"

    def prepare(source):
        prepare_onnx.main(
            [
                str(source),
                "--output-dir",
                str(directory),
                "--size",
                "8x8",
                "--scale",
                "1",
                "--precision",
                "fp16",
            ]
        )

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(prepare, sources))
    assert len(intermediate) == len(set(intermediate.values())) == 2
    result = directory / "same_8x8_fp16.onnx"
    receipt = read_preparation(result, inspect_onnx_bundle(result).identity())
    source = next(s for s in sources if inspect_onnx_bundle(s).identity() == receipt["source"])
    import onnx

    assert onnx.load(result).graph.initializer == onnx.load(source).graph.initializer
    assert set(directory.iterdir()) == {result, preparation_path(result)}


def test_scale_guard_sees_a_variant_published_during_conversion(tmp_path, make_weighted_onnx):
    from trtvideo.models.onnx_preparation import record_preparation

    source = make_weighted_onnx(tmp_path / "source.onnx", dynamic=True)
    before = inspect_onnx_bundle(source).identity()
    output = tmp_path / "out" / "source_64x64.onnx"
    with (
        pytest.raises(OnnxBundleError, match="--output-dir"),
        record_preparation(
            source, before, output, width=64, height=64, scale=2, precision="fp32"
        ) as staged,
    ):
        make_weighted_onnx(staged, weight=0.25)
        # A second writer finishes first, while the other graph is still private.
        prepare_onnx.main(
            [str(source), "--output-dir", str(output.parent), "--size", "64x64", "--scale", "1"]
        )
        original = output.read_bytes(), preparation_path(output).read_bytes()
    assert (output.read_bytes(), preparation_path(output).read_bytes()) == original


def test_export_filename_uses_explicit_model_name() -> None:
    assert (
        export_filename_for_target("liveaction_span", {"name": "1080p", "h": 1080, "w": 1920})
        == "liveaction_span_1080p.onnx"
    )


def test_preparation_can_share_unchanged_source_weights(tmp_path, make_weighted_onnx):
    from trtvideo.models.onnx_preparation import record_preparation

    source = make_weighted_onnx(tmp_path / "source.onnx", external=True)
    destination = tmp_path / "new.onnx"
    weights = tmp_path / "weights.bin"
    inode = weights.stat().st_ino
    before = inspect_onnx_bundle(source)
    with record_preparation(
        source, before.identity(), destination, width=64, height=64, scale=1, precision="fp32"
    ) as staged:
        make_weighted_onnx(staged, external=True)
    assert weights.stat().st_ino == inode
    assert inspect_onnx_bundle(source) == inspect_onnx_bundle(destination) == before


def test_publication_does_not_overwrite_unrelated_external_weights(tmp_path, make_weighted_onnx):
    from trtvideo.models.onnx_preparation import record_preparation

    source = make_weighted_onnx(tmp_path / "source.onnx")
    destination = tmp_path / "shared" / "new.onnx"
    destination.parent.mkdir()
    existing = destination.parent / "weights.bin"
    existing.write_bytes(b"belongs to another model")
    with (
        pytest.raises(OnnxBundleError, match="Conflicting external output weights"),
        record_preparation(
            source,
            inspect_onnx_bundle(source).identity(),
            destination,
            width=64,
            height=64,
            scale=1,
            precision="fp32",
        ) as staged,
    ):
        make_weighted_onnx(staged, external=True)
    assert existing.read_bytes() == b"belongs to another model"
    assert set(destination.parent.iterdir()) == {existing}


def test_export_filename_for_custom_target() -> None:
    assert (
        export_filename_for_target(
            "model",
            {"name": "640x360", "h": 360, "w": 640},
        )
        == "model_640x360.onnx"
    )


@pytest.mark.parametrize(
    ("model", "output"), [("--model-path", "--output-dir"), ("--model_path", "--output_dir")]
)
def test_export_parser_accepts_both_path_spellings(model, output) -> None:
    args = build_parser().parse_args([model, "source.pth", output, "result"])
    assert (args.model_path, args.output_dir) == ("source.pth", "result")


def test_export_parser_defaults_to_all_standard_sizes() -> None:
    args = build_parser().parse_args([])

    assert args.size == []


def test_export_parser_accepts_selected_sizes() -> None:
    args = build_parser().parse_args(["--size", "1280x720", "--size", "640x360"])

    assert args.size == ["1280x720", "640x360"]


def test_export_parser_accepts_explicit_conformance_report() -> None:
    args = build_parser().parse_args(["--conformance-report", "/tmp/model-report.json"])

    assert args.conformance_report == Path("/tmp/model-report.json")


def test_pixel_unshuffle_transposes_spatial_offsets_after_channels() -> None:
    assert PIXEL_UNSHUFFLE_TRANSPOSE_PERMUTATION == (0, 1, 3, 5, 2, 4)


def test_channel_major_export_rejects_onnx_space_to_depth() -> None:
    node = type("Node", (), {"op_type": "SpaceToDepth"})()
    graph = type("Graph", (), {"node": [node]})()
    model = type("Model", (), {"graph": graph})()

    with pytest.raises(RuntimeError, match="incompatible channel ordering"):
        _validate_channel_major_unshuffle_graph(model)


def test_fp16_names_avoid_existing_cast_outputs_and_cover_subgraphs():
    from onnx import helper

    occupied = "x_cast_to_trtvideo_node_0"
    branch = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "branch", [], [])
    graph = helper.make_graph(
        [
            helper.make_node("Shape", ["x"], ["shape"]),
            helper.make_node("Identity", ["x"], [occupied], name="keep"),
            helper.make_node("If", ["cond"], ["z"], then_branch=branch, else_branch=branch),
        ],
        "root",
        [],
        [],
    )
    prepare_onnx._name_unnamed_nodes(graph)
    names = [node.name for node in graph.node]
    names.extend(attr.g.node[0].name for attr in graph.node[2].attribute)
    assert all(names) and len(set(names)) == 5
    assert names[1] == "keep"
    assert f"x_cast_to_{names[0]}" != occupied


def test_fp16_conversion_suppresses_only_expected_truncation_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_weighted_onnx,
) -> None:
    import onnx

    source = make_weighted_onnx(tmp_path / "model.onnx")

    def convert(model, *, keep_io_types, check_fp16_ready):
        assert keep_io_types and check_fp16_ready
        warnings.warn(
            "the float32 number 4e-08 will be truncated to 1e-07",
            UserWarning,
            stacklevel=1,
        )
        warnings.warn("actionable converter warning", UserWarning, stacklevel=1)
        return model

    converter = SimpleNamespace(convert_float_to_float16=convert)
    monkeypatch.setattr(prepare_onnx, "_fp16_converter", lambda: converter)

    output = tmp_path / "model_fp16.onnx"
    with pytest.warns(UserWarning, match="actionable converter warning") as emitted:
        convert_to_mixed_precision(str(source), str(output))

    assert len(emitted) == 1
    assert [node.op_type for node in onnx.load(output).graph.node] == ["Mul"]


def test_changed_fp16_boundaries_are_bridged_by_real_casts(
    tmp_path, make_weighted_onnx, monkeypatch
):
    import onnx

    def convert(model, **kwargs):
        graph = model.graph
        graph.input[0].type.tensor_type.elem_type = onnx.TensorProto.FLOAT16
        graph.output[0].type.tensor_type.elem_type = onnx.TensorProto.FLOAT16
        graph.initializer[0].CopyFrom(
            onnx.helper.make_tensor("gain", onnx.TensorProto.FLOAT16, [1], [0.5])
        )
        graph.node[0].name = "input_trtvideo_internal"
        return model

    converter = SimpleNamespace(convert_float_to_float16=convert)
    monkeypatch.setattr(prepare_onnx, "_fp16_converter", lambda: converter)
    source = make_weighted_onnx(tmp_path / "source.onnx")
    output = tmp_path / "out.onnx"
    convert_to_mixed_precision(str(source), str(output))
    model = onnx.load(output)
    onnx.checker.check_model(model, full_check=True)
    first, body, last = model.graph.node
    assert first.op_type == last.op_type == "Cast"
    assert first.input[0] == "input" and last.output[0] == "output"
    assert first.output[0] == body.input[0] != body.name
    assert body.output[0] == last.input[0]
    assert first.attribute[0].i == onnx.TensorProto.FLOAT16
    assert last.attribute[0].i == onnx.TensorProto.FLOAT


@pytest.mark.parametrize("change", ["input", "output", "dtype"])
def test_changed_binding_preserves_graph_weights_and_receipt(
    tmp_path, make_weighted_onnx, monkeypatch, change
):
    import onnx

    from trtvideo.models import onnx_preparation

    source = make_weighted_onnx(tmp_path / "source.onnx")
    out = tmp_path / "out"
    out.mkdir()
    existing = make_weighted_onnx(out / "source_fp16.onnx", external=True)
    preparation_path(existing).write_text("previous receipt")
    before = {p: p.read_bytes() for p in out.iterdir()}

    def convert(src, dst):
        model = onnx.load(src)
        graph = model.graph
        if change == "input":
            graph.input[0].name = graph.node[0].input[0] = "changed"
        elif change == "output":
            graph.output[0].name = graph.node[0].output[0] = "changed"
        else:
            graph.node[0].output[0] = "inner"
            graph.output[0].type.tensor_type.elem_type = onnx.TensorProto.FLOAT16
            graph.node.append(
                onnx.helper.make_node("Cast", ["inner"], ["output"], to=onnx.TensorProto.FLOAT16)
            )
        onnx.save(model, dst)

    monkeypatch.setattr(prepare_onnx, "_fp16_converter", lambda: None)
    monkeypatch.setattr(onnx_preparation, "current_fp16_converter", lambda: {})
    monkeypatch.setattr(prepare_onnx, "convert_to_mixed_precision", convert)
    with pytest.raises(SystemExit, match="changed ONNX input/output"):
        prepare_onnx.main([str(source), "--output-dir", str(out), "--precision", "fp16"])
    assert {p: p.read_bytes() for p in out.iterdir()} == before


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1280x720", {"name": "720p", "h": 720, "w": 1280}),
        ("1920*1080", {"name": "1080p", "h": 1080, "w": 1920}),
        ("640x360", {"name": "640x360", "h": 360, "w": 640}),
    ],
)
def test_parse_size(value: str, expected: dict[str, int | str]) -> None:
    assert parse_size(value) == expected


@pytest.mark.parametrize("value", ["bad", "0x720", "1280x0", "-1x720"])
def test_parse_size_exits_for_invalid_values(value: str) -> None:
    with pytest.raises(SystemExit):
        parse_size(value)


@pytest.mark.parametrize(
    ("variant", "precision", "expected"),
    [
        ("720p", "fp32", "model_720p.onnx"),
        ("720p", "fp16", "model_720p_fp16.onnx"),
        (None, "fp16", "model_fp16.onnx"),
    ],
)
def test_output_path_for_variant(
    variant: str | None,
    precision: ONNXPrecision,
    expected: str,
) -> None:
    assert output_path_for_variant("/tmp/onnx", "model", variant, precision) == os.path.join(
        "/tmp/onnx",
        expected,
    )
