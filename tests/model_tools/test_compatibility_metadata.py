"""Verify the ONNX metadata boundary between export and compatibility planning."""

from pathlib import Path

from trtvideo.cli.export_onnx import _set_export_metadata
from trtvideo.compatibility.workflow import inspect_onnx_contract


def test_exported_scale_survives_dynamic_onnx_roundtrip(tmp_path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    shape = [1, 3, "height", "width"]
    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "restoration",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
    )
    model = helper.make_model(graph)
    _set_export_metadata(model, scale=1)
    path = tmp_path / "restoration.onnx"
    onnx.save(model, path)

    contract = inspect_onnx_contract(path)

    assert contract.dynamic
    assert contract.scale == 1
