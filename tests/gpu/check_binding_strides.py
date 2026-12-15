"""Opt-in identity-engine regression for the production CV-CUDA/TensorRT bindings."""

from __future__ import annotations

import subprocess
import unittest
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cvcuda
import numpy as np
import tensorrt as trt
from check_onnx_provenance import write_input
from cuda.bindings import runtime as cudart

from trtvideo.runtime.bindings import TensorBindingError
from trtvideo.runtime.cvcuda_tensorrt import TRT_LOGGER, CvcudaTensorRTRuntime
from trtvideo.runtime.errors import EngineContractError, EngineLoadError


def _build_identity(
    path: Path,
    shape: tuple[int, ...],
    dtype: trt.DataType,
    *,
    output_dtype: trt.DataType | None = None,
    output_format: trt.TensorFormat = trt.TensorFormat.LINEAR,
) -> None:
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network()
    source = network.add_input("source", dtype, shape)
    layer = (
        network.add_identity(source)
        if output_dtype is None or output_dtype == dtype
        else network.add_cast(source, output_dtype)
    )
    output = layer.get_output(0)
    output.name = "result"
    network.mark_output(output)
    output.allowed_formats = 1 << int(output_format)
    engine = builder.build_serialized_network(network, builder.create_builder_config())
    assert engine is not None, "Failed to build the identity engine"
    path.write_bytes(bytes(engine))


def _finish_uploads() -> None:
    # Pageable H2D copies on stream 0 can outlive the host call. The runtime
    # consumes these fixtures on a separate non-blocking stream.
    (status,) = cudart.cudaStreamSynchronize(0)
    assert status == cudart.cudaError_t.cudaSuccess, f"Upload failed: {status}"


def _copy_planes(tensor: cvcuda.Tensor, host: np.ndarray, *, upload: bool) -> None:
    interface = tensor.cuda().__cuda_array_interface__
    assert host.flags.c_contiguous and tuple(interface["shape"]) == host.shape
    assert np.dtype(interface["typestr"]) == host.dtype
    _, plane_pitch, row_pitch, pixel_stride = interface.get("strides") or host.strides
    assert pixel_stride == host.itemsize
    for channel, plane in enumerate(host[0]):
        device_plane = int(interface["data"][0]) + channel * plane_pitch
        device = (device_plane, row_pitch)
        cpu = (plane.ctypes.data, plane.strides[0])
        if upload:
            dst, src, kind = device, cpu, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
        else:
            dst, src, kind = cpu, device, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
        (status,) = cudart.cudaMemcpy2D(*dst, *src, plane.strides[0], plane.shape[0], kind)
        assert status == cudart.cudaError_t.cudaSuccess, f"cudaMemcpy2D failed: {status}"
    if upload:
        _finish_uploads()


class BindingStridesTest(unittest.TestCase):
    def test_context_keeps_its_parents_alive(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory, "identity.engine")
            _build_identity(path, (1, 3, 32, 32), trt.float32)
            runtime = CvcudaTensorRTRuntime(str(path), quiet=True)
            runtime.execute()
            runtime.synchronize()
            context = runtime.context
            engine = weakref.ref(runtime.engine)
            factory = weakref.ref(runtime._trt_runtime)
            bindings = [weakref.ref(obj) for obj in (runtime.gpu_input, runtime.gpu_output)]
            del runtime
            self.assertIsNotNone(engine())
            self.assertIsNotNone(factory())
            del context
            self.assertIsNone(engine())
            self.assertIsNone(factory())
            self.assertTrue(all(ref() is None for ref in bindings))

    def _check_widths(self, input_dtype: trt.DataType, output_dtype: trt.DataType) -> None:
        for width in (854, 1280):
            with self.subTest(width=width), TemporaryDirectory() as directory:
                shape = (1, 3, 480, width)
                path = Path(directory, "identity.engine")
                _build_identity(path, shape, input_dtype, output_dtype=output_dtype)
                runtime = CvcudaTensorRTRuntime(str(path), quiet=True)
                values = np.random.default_rng(0).integers(1024, size=shape, dtype=np.int16)
                dtype = trt.nptype(input_dtype)
                source = values.astype(dtype) / dtype(1024)
                expected = source.astype(trt.nptype(output_dtype), copy=False)
                # Mark unwritten pixels even if both bindings have the same padding.
                actual = np.full_like(expected, -1)
                _copy_planes(runtime.gpu_input, source, upload=True)
                _copy_planes(runtime.gpu_output, actual, upload=True)

                result = runtime.execute()
                runtime.synchronize()
                _copy_planes(result, actual, upload=False)
                np.testing.assert_array_equal(actual, expected)

    def test_fp32_identity(self) -> None:
        # A bad job must not terminate the worker or prevent the next inference.
        with TemporaryDirectory() as directory:
            broken = Path(directory, "broken.engine")
            broken.write_bytes(b"not a TensorRT plan")
            with self.assertRaisesRegex(EngineLoadError, "Failed to load engine"):
                CvcudaTensorRTRuntime(str(broken))
        self._check_widths(trt.float32, trt.float32)

    def test_null_execution_context(self) -> None:
        with TemporaryDirectory() as directory, patch.object(trt, "Runtime") as factory:
            path = Path(directory, "fake.engine")
            path.touch()
            engine = factory.return_value.deserialize_cuda_engine.return_value
            engine.create_execution_context.return_value = None
            with self.assertRaisesRegex(EngineLoadError, "Cannot create execution context"):
                CvcudaTensorRTRuntime(str(path))
            engine.get_tensor_name.assert_not_called()

    def test_unsupported_contract(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory, "gray.engine")
            _build_identity(path, (1, 1, 32, 32), trt.float32)
            with self.assertRaisesRegex(EngineContractError, "static single-frame RGB"):
                CvcudaTensorRTRuntime(str(path))

    def test_cli_engine_error_preserves_output(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_input(root / "input.mp4")
            (root / "bad.engine").write_bytes(b"not a TensorRT plan")
            output = root / "output.mp4"
            output.write_bytes(b"existing output")
            result = subprocess.run(
                [
                    "trtvideo",
                    "--engine",
                    "bad.engine",
                    "--input",
                    "input.mp4",
                    "--output",
                    "output.mp4",
                    "--max-frames",
                    "1",
                    "--result-json",
                    "-",
                ],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(result.stderr.count("ERROR: Failed to load engine"), 1, result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertEqual(output.read_bytes(), b"existing output")

    def test_rejects_nonlinear_output(self) -> None:
        refs = {}

        class ObservedRuntime(CvcudaTensorRTRuntime):
            def _binding_pointer(self, spec, tensor):
                if spec == self.output_specs[0]:
                    refs.update(
                        context=weakref.ref(self.context),
                        engine=weakref.ref(self.engine),
                        factory=weakref.ref(self._trt_runtime),
                        stream=weakref.ref(self.stream),
                        input=weakref.ref(self.gpu_input),
                        output=weakref.ref(self.gpu_output),
                    )
                return super()._binding_pointer(spec, tensor)

        with TemporaryDirectory() as directory:
            path = Path(directory, "hwc.engine")
            _build_identity(path, (1, 3, 64, 64), trt.float32, output_format=trt.TensorFormat.HWC)
            with self.assertRaisesRegex(TensorBindingError, "binding 'result'.*LINEAR.*HWC"):
                ObservedRuntime(str(path), quiet=True)
            self.assertTrue(refs, "output validation was not reached")
            self.assertEqual([name for name, ref in refs.items() if ref() is not None], [])

    def test_fp16_identity(self) -> None:
        self._check_widths(trt.float16, trt.float16)

    def test_mixed_bindings(self) -> None:
        for src, dst in ((trt.float16, trt.float32), (trt.float32, trt.float16)):
            with self.subTest(src=src, dst=dst):
                self._check_widths(src, dst)


if __name__ == "__main__":
    unittest.main()
