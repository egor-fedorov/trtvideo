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


def resize_to_input(root: Path, *, round_down: bool) -> Path:
    """Resize to the input size, optionally rounding spatial dimensions down to even."""
    nodes = [helper.make_node("Shape", ["x"], ["size"])]
    sizes = "size"
    if round_down:
        divisor = helper.make_tensor("two", TensorProto.INT64, [4], [1, 1, 2, 2])
        nodes.extend(
            [
                helper.make_node("Constant", [], ["two"], value=divisor),
                helper.make_node("Div", ["size", "two"], ["half"]),
                helper.make_node("Mul", ["half", "two"], ["even"]),
            ]
        )
        sizes = "even"
    nodes.append(helper.make_node("Resize", ["x", "", "", sizes], ["y"]))
    for node in nodes:
        node.name = node.op_type
    graph = helper.make_graph(
        nodes,
        "resize",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, "oh", "ow"])],
    )
    source = root / "resize.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), source)
    return source
