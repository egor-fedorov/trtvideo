"""Verify the ONNX metadata boundary between export and compatibility planning."""

from dataclasses import replace
from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from tests.integration.onnx_fixtures import resize_to_input, shape_preserving_model
from trtvideo.cli import prepare_onnx
from trtvideo.cli.export_onnx import _set_export_metadata
from trtvideo.compatibility.workflow import (
    CompatibilityOptions,
    CompatibilityWorkflowError,
    build_plan,
    inspect_onnx_contract,
)
from trtvideo.models.onnx_bundle import inspect_onnx_bundle
from trtvideo.models.onnx_preparation import preparation_path, read_preparation


def identity(tmp_path: Path, shape, output=None, *, scale=None) -> Path:
    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "restoration",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, output or shape)],
    )
    model = helper.make_model(graph)
    if scale is not None:
        _set_export_metadata(model, scale=scale)
    path = tmp_path / "restoration.onnx"
    onnx.save(model, path)
    return path


def test_exported_scale_survives_dynamic_onnx_roundtrip(tmp_path: Path) -> None:
    path = identity(tmp_path, [1, 3, "height", "width"], scale=1)

    contract = inspect_onnx_contract(path)

    assert contract.dynamic
    assert contract.scale == 1


@pytest.mark.parametrize(
    ("inputs", "outputs", "scale", "expected"),
    [
        (["N", 3, 192, 320], None, None, (320, 192)),
        ([1, 3, "H", 320], None, None, (320, 720)),
        ([1, 3, 192, "W"], None, None, (1280, 192)),
        ([1, 3, 192, 320], [1, 3, "H", "W"], 1, (320, 192)),
        ([1, 3, "H", "W"], [1, 3, 192, 320], 1, (320, 192)),
    ],
)
def test_plan_and_preparation_preserve_each_fixed_axis(tmp_path, inputs, outputs, scale, expected):
    path = identity(tmp_path, inputs, outputs)
    options = CompatibilityOptions(
        "onnx",
        path,
        "test",
        "https://example.org",
        "MIT",
        tmp_path / "out",
        scale=scale,
        dry_run=True,
    )
    plan = build_plan(options)
    width, height = expected
    assert (plan.width, plan.height, plan.scale) == (width, height, 1)
    step = next(s for s in plan.steps if s.key == "prepare")
    assert f"{width}x{height}" in step.command
    assert not options.output_dir.exists()
    with pytest.raises(CompatibilityWorkflowError, match="does not match"):
        build_plan(
            replace(options, input_video=tmp_path / "other.mp4"), video_probe=lambda _: (8, 8)
        )
    args = [str(path), "--output-dir", str(tmp_path), "--size", f"{width}x{height}"]
    prepare_onnx.main(args + (["--scale", str(scale)] if scale else []))
    output = tmp_path / f"restoration_{width}x{height}.onnx"
    assert not inspect_onnx_contract(output).dynamic
    onnx.checker.check_model(str(output), full_check=True)


@pytest.mark.parametrize(
    ("inputs", "outputs", "expected"),
    [
        (["side", "side"], ["out_h", "out_w"], (720, 720)),
        (["h", "w"], ["side", "side"], (720, 720)),
        (["side", "side"], [192, "out_w"], (192, 192)),
        (["h", 320], ["side", "side"], (320, 320)),
        (["height", "width"], ["out_h", "out_w"], (1280, 720)),
        ([None, None], [None, None], (1280, 720)),
    ],
)
def test_default_clip_respects_spatial_symbols(tmp_path, inputs, outputs, expected):
    source = identity(tmp_path, [1, 3, *inputs], [1, 3, *outputs])
    options = CompatibilityOptions(
        "onnx", source, "test", "https://example.org", "MIT", tmp_path / "out", scale=1
    )
    plan = build_plan(options)
    assert (plan.width, plan.height) == expected
    assert not options.output_dir.exists()
    width, height = expected
    prepare_onnx.main([str(source), "--scale", "1", "--output-dir", str(options.output_dir)])
    shapes = {inspect_onnx_contract(p).input_shape for p in options.output_dir.glob("*.onnx")}
    assert (1, 3, height, width) in shapes
    if expected == (720, 720):
        assert shapes == {(1, 3, 720, 720), (1, 3, 1080, 1080)}


def test_square_contract_rejects_rectangular_video_and_explicit_sizes_before_writing(tmp_path):
    source = identity(tmp_path, [1, 3, "side", "side"])
    out = tmp_path / "prepared"
    options = CompatibilityOptions(
        "onnx",
        source,
        "test",
        "https://example.org",
        "MIT",
        out,
        scale=1,
        dry_run=True,
        input_video=tmp_path / "clip.mp4",
    )
    with pytest.raises(CompatibilityWorkflowError, match="side"):
        build_plan(options, video_probe=lambda _: (320, 192))
    plan = build_plan(options, video_probe=lambda _: (192, 192))
    assert (plan.width, plan.height) == (192, 192)
    args = [str(source), "--output-dir", str(out), "--scale", "1", "--size", "192x192"]
    with pytest.raises(SystemExit, match="side"):
        prepare_onnx.main([*args, "--size", "320x192"])
    assert not out.exists()
    prepare_onnx.main(args)
    assert (out / "restoration_192x192.onnx").is_file()


def test_upscaler_can_reuse_input_axis_labels_on_its_output(tmp_path):
    # Some SPAN exports label both tensors H/W even though the graph doubles them.
    shape = [1, 3, "height", "width"]
    graph = helper.make_graph(
        [helper.make_node("Resize", ["x", "", "scales"], ["y"], mode="nearest")],
        "upscale",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
        [helper.make_tensor("scales", TensorProto.FLOAT, [4], [1, 1, 2, 2])],
    )
    source = tmp_path / "upscale.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), source)
    options = CompatibilityOptions(
        "onnx", source, "test", "https://example.org", "MIT", tmp_path / "out", scale=2
    )
    plan = build_plan(options)
    assert (plan.width, plan.height, plan.scale) == (1280, 720, 2)
    prepare_onnx.main(
        [str(source), "--output-dir", str(tmp_path), "--size", "64x48", "--scale", "2"]
    )
    assert inspect_onnx_contract(tmp_path / "upscale_64x48.onnx").output_shape == (1, 3, 96, 128)


@pytest.mark.parametrize("scale", [None, 0, -1])
def test_ambiguous_or_invalid_scale_creates_nothing(tmp_path, scale):
    path = identity(tmp_path, [1, 3, "H", "W"])
    args = [str(path), "--output-dir", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="--scale"):
        prepare_onnx.main(args + ([] if scale is None else ["--scale", str(scale)]))
    assert not (tmp_path / "out").exists()


def test_inconsistent_output_does_not_replace_valid_graph_or_receipt(tmp_path):
    path = identity(tmp_path, [1, 3, "H", "W"])
    args = [str(path), "--size", "64x64", "--output-dir", str(tmp_path), "--scale"]
    prepare_onnx.main([*args, "1"])
    output = tmp_path / "restoration_64x64.onnx"
    previous = output.read_bytes(), preparation_path(output).read_bytes()
    with pytest.raises(SystemExit, match="ONNX validation failed"):
        prepare_onnx.main([*args, "2"])
    assert previous == (output.read_bytes(), preparation_path(output).read_bytes())
    receipt = read_preparation(output, inspect_onnx_bundle(output).identity())
    assert receipt is not None and receipt["scale"] == 1


@pytest.mark.parametrize("op", ["Reshape", "Resize"])
def test_computed_output_cannot_replace_previous_graph_and_receipt(tmp_path, op):
    source = shape_preserving_model(tmp_path, op)
    original = inspect_onnx_bundle(source)
    out = tmp_path / "out"
    args = [str(source), "--size", "64x64", "--output-dir", str(out), "--scale"]
    prepare_onnx.main([*args, "1"])
    graph = out / "model_64x64.onnx"
    receipt = preparation_path(graph)
    previous = graph.read_bytes(), receipt.read_bytes()
    with pytest.raises(SystemExit, match="ONNX validation failed"):
        prepare_onnx.main([*args, "2"])
    assert previous == (graph.read_bytes(), receipt.read_bytes())
    assert set(out.iterdir()) == {graph, receipt}
    assert inspect_onnx_bundle(source) == original


@pytest.mark.parametrize("old_receipt", ["valid", "missing", "corrupt", "mismatched"])
def test_computed_resize_cannot_overwrite_another_scale(tmp_path, old_receipt):
    source = resize_to_input(tmp_path, round_down=True)
    out = tmp_path / "out"
    args = [str(source), "--output-dir", str(out), "--size", "64x64", "--scale"]
    prepare_onnx.main([*args, "1"])
    prepare_onnx.main([*args, "1"])  # Refreshing the same variant is allowed.
    graph = out / "resize_64x64.onnx"
    receipt = preparation_path(graph)
    if old_receipt == "missing":
        receipt.unlink()
    elif old_receipt == "corrupt":
        receipt.write_bytes(b"corrupt")
    elif old_receipt == "mismatched":
        model = onnx.load(graph)
        model.doc_string = "changed after preparation"
        onnx.save(model, graph)
    before = {path: path.read_bytes() for path in out.iterdir()}
    with pytest.raises(SystemExit, match="--output-dir"):
        prepare_onnx.main([*args, "2"])
    assert {path: path.read_bytes() for path in out.iterdir()} == before


def test_unverifiable_custom_shapes_warn_instead_of_claiming_proof(tmp_path, capsys):
    source = identity(tmp_path, [1, 3, "h", "w"], [1, 3, "out_h", "out_w"])
    model = onnx.load(source)
    model.graph.node[0].domain = "test.plugin"
    model.graph.node[0].op_type = "Upscale"
    model.opset_import.append(helper.make_opsetid("test.plugin", 1))
    onnx.save(model, source)
    prepare_onnx.main(
        [str(source), "--output-dir", str(tmp_path), "--size", "64x48", "--scale", "2"]
    )
    assert "cannot verify all custom operator shapes" in capsys.readouterr().err
    assert (tmp_path / "restoration_64x48.onnx").is_file()


def test_scale_metadata_and_explicit_size_are_not_overrides(tmp_path):
    path = identity(tmp_path, ["N", 3, 192, 320], scale=1)
    args = [str(path), "--output-dir", str(tmp_path)]
    with pytest.raises(SystemExit, match="conflicts"):
        prepare_onnx.main([*args, "--scale", "2"])
    with pytest.raises(SystemExit, match="does not match"):
        prepare_onnx.main([*args, "--size", "1280x720"])
    prepare_onnx.main(args)
    assert (tmp_path / "restoration_320x192.onnx").is_file()
