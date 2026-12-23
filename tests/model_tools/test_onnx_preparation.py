"""Exercise prepared shapes with the real FP16 converter and CPU ONNX Runtime."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from tests.integration.onnx_fixtures import resize_to_input, shape_preserving_model
from trtvideo.cli import prepare_onnx
from trtvideo.models.onnx_bundle import inspect_onnx_bundle
from trtvideo.models.onnx_preparation import preparation_path, read_preparation


@pytest.mark.parametrize("op", ["Reshape", "Resize"])
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_computed_size_matches_execution(tmp_path, op, precision):
    source = shape_preserving_model(tmp_path, op)
    out = tmp_path / "out"
    args = [
        str(source),
        "--output-dir",
        str(out),
        "--size",
        "64x48",
        "--precision",
        precision,
        "--scale",
    ]
    prepare_onnx.main([*args, "1"])
    (graph,) = out.glob("*.onnx")
    receipt = read_preparation(graph, inspect_onnx_bundle(graph).identity())
    assert receipt is not None and receipt["scale"] == 1
    assert receipt["precision"] == precision
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(graph), session_options, providers=["CPUExecutionProvider"])
    (result,) = session.run(None, {"x": np.ones((1, 3, 48, 64), np.float32)})
    assert result.shape == tuple(session.get_outputs()[0].shape) == (1, 3, 48, 64)
    np.testing.assert_array_equal(result, 0.5)

    before = graph.read_bytes(), preparation_path(graph).read_bytes()
    with pytest.raises(SystemExit, match="ONNX validation failed"):
        prepare_onnx.main([*args, "2"])
    assert before == (graph.read_bytes(), preparation_path(graph).read_bytes())


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_computed_resize_preserves_executable_variant(tmp_path, precision):
    source = resize_to_input(tmp_path, round_down=True)
    out = tmp_path / "out"
    args = [
        str(source),
        "--output-dir",
        str(out),
        "--precision",
        precision,
        "--size",
        "64x64",
        "--scale",
    ]
    prepare_onnx.main([*args, "1"])
    (graph,) = out.glob("*.onnx")
    before = graph.read_bytes(), preparation_path(graph).read_bytes()
    with pytest.raises(SystemExit, match="--output-dir"):
        prepare_onnx.main([*args, "2"])
    assert (graph.read_bytes(), preparation_path(graph).read_bytes()) == before
    inputs = np.ones((1, 3, 64, 64), np.float32)
    session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    (output,) = session.run(None, {"x": inputs})
    np.testing.assert_array_equal(output, inputs)


@pytest.mark.parametrize("existing_name", ["", "trtvideo_node_0"])
def test_fp16_names_only_unnamed_nodes_before_inserting_casts(tmp_path, existing_name):
    source = resize_to_input(tmp_path, round_down=False)
    model = onnx.load(source)
    model.graph.node[0].name = ""
    model.graph.node[1].name = existing_name
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, source)
    original = source.read_bytes()
    out = tmp_path / "out"
    args = [
        str(source),
        "--output-dir",
        str(out),
        "--precision",
        "fp16",
        "--size",
        "64x64",
        "--scale",
        "1",
    ]
    prepare_onnx.main(args)
    (graph,) = out.glob("*.onnx")
    onnx.checker.check_model(str(graph), full_check=True)
    nodes = onnx.load(graph).graph.node
    names = {node.op_type: node.name for node in nodes if node.op_type in {"Shape", "Resize"}}
    assert names["Shape"] and names["Resize"] and names["Shape"] != names["Resize"]
    if existing_name:
        assert names["Resize"] == existing_name
    data = np.ones((1, 3, 64, 64), np.float32)
    session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    (output,) = session.run(None, {"x": data})
    np.testing.assert_array_equal(output, data)
    prepared = graph.read_bytes()
    prepare_onnx.main(args)
    assert graph.read_bytes() == prepared
    assert source.read_bytes() == original


def test_preparation_checks_the_converted_graph_before_publication(tmp_path, monkeypatch):
    source = shape_preserving_model(tmp_path, "Reshape")
    out = tmp_path / "out"
    convert = prepare_onnx.convert_to_mixed_precision

    def wrong_height(src, dst):
        convert(src, dst)
        converted = onnx.load(dst)
        # Leave no cached intermediate shape to contradict the final Cast directly.
        del converted.graph.value_info[:]
        converted.graph.output[0].type.tensor_type.shape.dim[2].dim_value = 128
        onnx.save(converted, dst)

    monkeypatch.setattr(prepare_onnx, "convert_to_mixed_precision", wrong_height)
    with pytest.raises(SystemExit, match="ONNX validation failed"):
        prepare_onnx.main(
            [
                str(source),
                "--output-dir",
                str(out),
                "--size",
                "64x64",
                "--precision",
                "fp16",
                "--scale",
                "1",
            ]
        )
    assert not list(out.iterdir())
