"""TensorRT runtime backed by CV-CUDA tensors instead of PyTorch."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, TextIO

import tensorrt as trt

from trtvideo.models.manifest import ModelSpec, TensorDType, TensorSpec, make_upscale_model_spec
from trtvideo.runtime.bindings import TensorBindingError, validate_binding_strides
from trtvideo.runtime.cuda import CudaEvent, device_name, set_device
from trtvideo.runtime.errors import EngineContractError, EngineLoadError

if TYPE_CHECKING:
    import cvcuda


class _RuntimeLogger(trt.ILogger):
    """Keep native diagnostics off the CLI's machine-readable stdout."""

    def log(self, severity: trt.ILogger.Severity, msg: str) -> None:
        if int(severity) <= int(trt.ILogger.Severity.WARNING):
            print(f"[TensorRT] {msg}", file=sys.stderr)


TRT_LOGGER = _RuntimeLogger()


def _cvcuda_dtype_from_trt(dtype: trt.DataType) -> cvcuda.Type:
    import cvcuda

    if dtype == trt.DataType.FLOAT:
        return cvcuda.Type.F32
    if dtype == trt.DataType.HALF:
        try:
            return cvcuda.Type.F16
        except (AttributeError, TypeError) as exc:
            raise TensorBindingError(
                f"CV-CUDA {cvcuda.__version__} cannot expose FP16 I/O bindings. "
                "Use an engine with FP32 input and output; internal FP16 precision is supported."
            ) from exc
    raise ValueError(f"Unsupported TensorRT tensor dtype: {dtype}")


def _model_dtype_from_trt(dtype: trt.DataType) -> TensorDType:
    if dtype == trt.DataType.FLOAT:
        return "fp32"
    if dtype == trt.DataType.HALF:
        return "fp16"
    raise ValueError(f"Unsupported TensorRT tensor dtype: {dtype}")


class CvcudaTensorRTRuntime:
    """Static RGB upscale engine using one CV-CUDA stream and owned GPU tensors."""

    def __init__(
        self,
        engine_path: str,
        quiet: bool = False,
        gpu_id: int = 0,
        log_stream: TextIO | None = None,
    ) -> None:
        set_device(gpu_id)
        import cvcuda

        self.quiet = quiet
        self.log_stream = log_stream if log_stream is not None else sys.stderr
        self.gpu_id = gpu_id
        self.gpu_name = device_name(gpu_id)
        self._trt_runtime = trt.Runtime(TRT_LOGGER)
        load_hint = (
            f"Failed to load engine {engine_path} on GPU {gpu_id} with TensorRT {trt.__version__}. "
            "If incompatible, rebuild with build-engine <model>.onnx."
        )
        try:
            with open(engine_path, "rb") as engine_file:
                engine = self._trt_runtime.deserialize_cuda_engine(engine_file.read())
        except OSError as exc:
            raise EngineLoadError(f"Cannot read engine {engine_path}: {exc}") from exc
        except RuntimeError as exc:
            raise EngineLoadError(f"{load_hint} {exc}") from exc
        if engine is None:
            raise EngineLoadError(load_hint)
        self.engine = engine
        try:
            context = self._create_context(engine)
        except RuntimeError as exc:
            raise EngineLoadError(
                f"Cannot create execution context on GPU {gpu_id}: {exc}"
            ) from exc
        if context is None:
            raise EngineLoadError(
                f"Cannot create execution context for {engine_path} on GPU {gpu_id}"
            )
        self.context = context
        input_names = []
        output_names = []
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                input_names.append(name)
            elif mode == trt.TensorIOMode.OUTPUT:
                output_names.append(name)
        if len(input_names) != 1 or len(output_names) != 1:
            raise EngineContractError(
                "Current video runtime requires exactly one TensorRT input and one output"
            )

        self.input_name = input_names[0]
        self.output_name = output_names[0]
        self.stream = cvcuda.Stream()
        self.stream_handle = int(self.stream.handle)
        self.input_shape, self.output_shape = self._binding_shapes()
        self.input_trt_dtype = self.engine.get_tensor_dtype(self.input_name)
        self.output_trt_dtype = self.engine.get_tensor_dtype(self.output_name)
        try:
            self.input_dtype = _cvcuda_dtype_from_trt(self.input_trt_dtype)
            self.output_dtype = _cvcuda_dtype_from_trt(self.output_trt_dtype)
            input_model_dtype = _model_dtype_from_trt(self.input_trt_dtype)
            output_model_dtype = _model_dtype_from_trt(self.output_trt_dtype)
        except ValueError as exc:
            raise EngineContractError(f"{exc}. Use FP16 or FP32 RGB bindings.") from exc

        try:
            self.model_spec: ModelSpec = make_upscale_model_spec(
                name=engine_path,
                input_name=self.input_name,
                output_name=self.output_name,
                input_shape=self.input_shape,
                output_shape=self.output_shape,
                input_dtype=input_model_dtype,
                output_dtype=output_model_dtype,
            )
        except ValueError as exc:
            raise EngineContractError(f"{exc}. Use a static single-frame RGB engine.") from exc

        self.input_specs = self.model_spec.inputs
        self.output_specs = self.model_spec.outputs
        _, _, self.input_h, self.input_w = self.input_shape
        _, _, self.output_h, self.output_w = self.output_shape

        self.gpu_input = cvcuda.Tensor(
            self.input_shape,
            self.input_dtype,
            layout="NCHW",
            rowalign=1,
        )
        self.gpu_output = cvcuda.Tensor(
            self.output_shape,
            self.output_dtype,
            layout="NCHW",
            rowalign=1,
        )
        input_ptr = self._binding_pointer(self.input_specs[0], self.gpu_input)
        output_ptr = self._binding_pointer(self.output_specs[0], self.gpu_output)
        if not self.context.set_tensor_address(self.input_name, input_ptr):
            raise TensorBindingError(f"Failed to bind TensorRT input tensor: {self.input_name}")
        if not self.context.set_tensor_address(self.output_name, output_ptr):
            raise TensorBindingError(f"Failed to bind TensorRT output tensor: {self.output_name}")

        if not quiet:
            print(f"  Engine: {engine_path}", file=self.log_stream)
            print(f"  GPU:    {self.gpu_name} (cuda:{gpu_id})", file=self.log_stream)
            print(
                f"  Input:  {self.input_w}x{self.input_h} {self.model_spec.inputs[0].dtype}",
                file=self.log_stream,
            )
            print(
                f"  Output: {self.output_w}x{self.output_h} {self.model_spec.outputs[0].dtype}",
                file=self.log_stream,
            )
            print(f"  Scale:  {self.model_spec.scale}x", file=self.log_stream)
            print("  Tensor buffers: CV-CUDA (PyTorch-free)", file=self.log_stream)

    def _create_context(self, engine: trt.ICudaEngine) -> trt.IExecutionContext | None:
        return engine.create_execution_context()

    def _binding_shapes(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return (
            tuple(self.engine.get_tensor_shape(self.input_name)),
            tuple(self.engine.get_tensor_shape(self.output_name)),
        )

    def _binding_pointer(self, spec: TensorSpec, tensor: cvcuda.Tensor) -> int:
        fmt = self.engine.get_tensor_format(spec.name)
        if fmt != trt.TensorFormat.LINEAR:
            raise TensorBindingError(
                f"Incompatible binding {spec.name!r} (shape={spec.shape}, dtype={spec.dtype}): "
                f"expected LINEAR TensorRT format, got {fmt}"
            )
        interface = tensor.cuda().__cuda_array_interface__
        validate_binding_strides(
            spec,
            trt_element_strides=tuple(self.context.get_tensor_strides(spec.name)),
            cuda_byte_strides=interface.get("strides"),
        )
        return int(interface["data"][0])

    def execute(self) -> cvcuda.Tensor:
        """Enqueue inference against the pre-bound CV-CUDA tensors."""
        if not self.context.execute_async_v3(self.stream_handle):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        return self.gpu_output

    def infer(
        self,
        inputs: Mapping[str, cvcuda.Tensor],
        *,
        stream: cvcuda.Stream | None = None,
        synchronize: bool | None = None,
    ) -> dict[str, cvcuda.Tensor]:
        """Run raw inference for callers that provide the pre-bound input tensor."""
        if stream is not None and stream is not self.stream:
            raise ValueError("CvcudaTensorRTRuntime uses its owned CV-CUDA stream")
        if inputs.get(self.input_name) is not self.gpu_input:
            raise ValueError("CvcudaTensorRTRuntime expects its preallocated input tensor")
        output = self.execute()
        if synchronize is not False:
            self.synchronize()
        return {self.output_name: output}

    def synchronize(self) -> None:
        """Wait for work queued on the runtime stream."""
        self.stream.sync()

    def create_timing_event(self) -> CudaEvent:
        """Create a CUDA event compatible with ProfileCollector."""
        return CudaEvent()
