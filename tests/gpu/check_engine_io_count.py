"""Verify build-engine's runtime I/O contract with the native ONNX parser."""

import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
from onnx import TensorProto, helper


class EngineIOCountTest(unittest.TestCase):
    def test_build_engine_io_count(self):
        for inputs, outputs in ((2, 1), (1, 2), (1, 1)):
            with self.subTest(inputs=inputs, outputs=outputs), TemporaryDirectory() as temp:
                root = Path(temp)
                source = root / "model.onnx"
                tensor = TensorProto.FLOAT
                x, y, z, w = (
                    helper.make_tensor_value_info(name, tensor, [1, 3, 8, 8])
                    for name in ("x", "y", "z", "w")
                )
                nodes = [helper.make_node("Add", ["x", "y" if inputs == 2 else "bias"], ["z"])]
                if outputs == 2:
                    nodes.append(helper.make_node("Neg", ["x"], ["w"]))
                graph = helper.make_graph(
                    nodes,
                    "io-count",
                    [x, y][:inputs],
                    [z, w][:outputs],
                    [] if inputs == 2 else [helper.make_tensor("bias", tensor, [1], [1.0])],
                )
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
                onnx.checker.check_model(model)
                onnx.save(model, source)
                result = subprocess.run(
                    ["build-engine", str(source), "--timing-cache", str(root / "timing.cache")],
                    capture_output=True,
                    text=True,
                )
                if inputs == outputs == 1:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertTrue((root / "model.engine").is_file())
                    self.assertTrue((root / "model.engine.json").is_file())
                else:
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn(f"inputs={inputs}, outputs={outputs}", result.stderr)
                    self.assertEqual(list(root.iterdir()), [source])


if __name__ == "__main__":
    unittest.main()
