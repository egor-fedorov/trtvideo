"""Isolated issue-13 worker; the public process command never selects a profile."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import tensorrt as trt

from benchmarks.scripts.dynamic_shapes.contract import load_declaration
from benchmarks.scripts.quality.capture_trtvideo import _write_gpu_tensor
from trtvideo.pipelines.config import ProcessConfig
from trtvideo.pipelines.nvcodec import NvcodecPipeline
from trtvideo.runtime.cvcuda_tensorrt import CvcudaTensorRTRuntime
from trtvideo.video.metadata import VideoMetadata


class ProfiledRuntime(CvcudaTensorRTRuntime):
    def __init__(self, engine, shape, contract, index):
        self.shape, self.contract, self.index = shape, contract, index
        super().__init__(str(engine), quiet=True)

    def _create_context(self, engine):
        return engine.create_execution_context(
            trt.ExecutionContextAllocationStrategy.ON_PROFILE_CHANGE
        )

    def _binding_shapes(self):
        engine, context = self.engine, self.context
        inp, out = self.input_name, self.output_name
        bounds = self.contract["profiles"]
        if (inp, out) != ("input", "output") or engine.num_optimization_profiles != len(bounds):
            raise ValueError("Engine I/O names or profile count differ from the sidecar")
        for i, expected in enumerate(bounds):
            if [list(s) for s in engine.get_tensor_profile_shape(inp, i)] != expected:
                raise ValueError(f"Engine profile {i} bounds differ from the sidecar")
            for name in (inp, out):
                if (
                    engine.get_tensor_dtype(name) != trt.float32
                    or engine.get_tensor_format(name, i) != trt.TensorFormat.LINEAR
                ):
                    raise ValueError(f"Expected FP32 LINEAR binding: {name}, profile {i}")
        if not context.set_optimization_profile_async(self.index, self.stream_handle):
            raise ValueError(f"Cannot select TensorRT profile {self.index}")
        if not context.set_input_shape(inp, self.shape) or context.infer_shapes():
            raise ValueError(f"Cannot resolve TensorRT shapes for {self.shape}")
        resolved = tuple(context.get_tensor_shape(inp)), tuple(context.get_tensor_shape(out))
        _, _, h, w = self.shape
        if resolved != (self.shape, (1, 3, 2 * h, 2 * w)):
            raise ValueError(f"Unexpected resolved shapes: {resolved}")
        return resolved


class ExperimentalPipeline(NvcodecPipeline):
    def _validate_video_input(self, info: VideoMetadata) -> None:
        super()._validate_video_input(info)
        self.shape = (1, 3, info.height, info.width)
        self.contract, self.index = load_declaration(self.config.engine_path, self.shape)

    def _create_runtime(self, info: VideoMetadata) -> CvcudaTensorRTRuntime:
        if self.contract["profiles"]:
            return ProfiledRuntime(self.config.engine_path, self.shape, self.contract, self.index)
        rt = super()._create_runtime(info)
        if (
            rt.input_shape != self.shape
            or rt.output_shape != (1, 3, info.height * 2, info.width * 2)
            or (rt.input_name, rt.output_name) != ("input", "output")
            or any(s.dtype != "fp32" for s in (*rt.input_specs, *rt.output_specs))
        ):
            raise ValueError("Static engine disagrees with shape declaration")
        return rt


class CapturePipeline(ExperimentalPipeline):
    frame_index = 0

    def _process_frame(self, raw_frame) -> None:
        super()._process_frame(raw_frame)
        if self.frame_index in (0, 499, 999):
            rt = self._runtime()
            rt.synchronize()
            for stage, tensor in (("input", rt.gpu_input), ("output", rt.gpu_output)):
                _write_gpu_tensor(
                    tensor,
                    stage=stage,
                    frame_index=self.frame_index,
                    output_dir=self.config.output_path.parent,
                )
        self.frame_index += 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("frames", type=int)
    p.add_argument("bitrate", type=int)
    p.add_argument("--capture", action="store_true")
    args = p.parse_args()
    args.output.with_suffix(".pid").write_text(str(os.getpid()))
    cfg = ProcessConfig(
        engine_path=args.engine,
        input_path=args.input,
        output_path=args.output,
        max_frames=args.frames,
        bitrate_mbps=args.bitrate,
        quiet=True,
        benchmark_lifecycle_path=args.output.with_suffix(".lifecycle.json"),
    )
    (CapturePipeline if args.capture else ExperimentalPipeline)(cfg).run()


if __name__ == "__main__":
    main()
