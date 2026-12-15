"""Small video models whose output dimensions depend on shape tensors."""

import struct
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def shape_preserving_model(root: Path, op: str) -> Path:
    inputs = ["scaled", "shape"] if op == "Reshape" else ["scaled", "", "", "shape"]
    graph = helper.make_graph(
        [
            helper.make_node("Mul", ["x", "gain"], ["scaled"], name="gain"),
            helper.make_node("Shape", ["x"], ["shape"], name="shape"),
            helper.make_node(op, inputs, ["y"], name=op),
        ],
        op,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, "out_h", "out_w"])],
        [helper.make_tensor("gain", TensorProto.FLOAT, [1], struct.pack("<f", 0.5), raw=True)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    source = root / "model.onnx"
    onnx.save_model(
        model, source, save_as_external_data=True, location="weights.bin", size_threshold=0
    )
    return source
