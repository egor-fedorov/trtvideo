"""Build actual static, two-point and ranged TensorRT plans from identical graph bytes."""

import argparse
import json
import time
from pathlib import Path

from benchmarks.scripts.dynamic_shapes.contract import (
    PLANS,
    SIZES,
    declaration,
    profiles,
    sha,
    write,
)

WORKLOAD = Path("benchmarks/workloads/liveaction_span_madrid.json")


def export(folder: Path) -> Path:
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    from trtvideo.cli.export_onnx import freeze_reparameterized_convs, load_model
    from trtvideo.cli.prepare_onnx import convert_to_mixed_precision

    model = json.loads(WORKLOAD.read_text())["model"]
    weights = Path(model["weights_path"])
    if sha(weights) != model["source"]["sha256"]:
        raise ValueError("SPAN checkpoint does not match the pinned Madrid workload")
    net = load_model(str(weights))
    torch.set_num_threads(1)
    freeze_reparameterized_convs(net)
    torch.manual_seed(13)
    probe = torch.rand(1, 3, 64, 96)
    program = torch.onnx.export(
        net,
        (probe,),
        dynamo=True,
        opset_version=18,
        input_names=["input"],
        output_names=["output"],
        dynamic_shapes=({2: torch.export.Dim("h"), 3: torch.export.Dim("w")},),
    )
    if program is None:
        raise ValueError("PyTorch did not return the exported ONNX graph")
    graph = program.model_proto
    for io in (graph.graph.input[0], graph.graph.output[0]):
        dims = io.type.tensor_type.shape.dim
        if [d.dim_value for d in dims[:2]] != [1, 3] or not all(d.dim_param for d in dims[2:]):
            raise ValueError(f"Exporter did not produce genuine dynamic spatial axes: {io.name}")
    original = folder / "span.fp32.onnx"
    onnx.save(graph, original)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(original), options, providers=["CPUExecutionProvider"])
    for x in (probe, torch.rand(1, 3, 72, 128)):
        with torch.inference_mode():
            y = net(x).numpy()
        actual = session.run(None, {"input": x.numpy()})[0]
        if not isinstance(actual, np.ndarray) or not np.isfinite(actual).all():
            raise ValueError("ONNX output is not a finite tensor")
        np.testing.assert_allclose(actual, y, atol=1e-4, rtol=1e-4, equal_nan=False)
    mixed = folder / "span.mixed.onnx"
    convert_to_mixed_precision(str(original), str(mixed))
    return mixed


def build(folder: Path, graph: Path, plan: str) -> None:
    import tensorrt as trt

    start = time.perf_counter()
    log = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(log)
    network = builder.create_network()
    if network is None:
        raise RuntimeError("Cannot create TensorRT network")
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(str(graph)):
        raise ValueError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    inp = network.get_input(0)
    if inp is None:
        raise ValueError("Missing input binding")
    if tuple(inp.shape) != (1, 3, -1, -1) or inp.dtype != trt.float32:
        raise ValueError(f"Unexpected input: {inp.shape}/{inp.dtype}")
    config = builder.create_builder_config()
    if config is None:
        raise RuntimeError("Cannot create builder config")
    config.builder_optimization_level = 5
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    cache = config.create_timing_cache(b"")
    if cache is None or not config.set_timing_cache(cache, False):
        raise RuntimeError("Cannot attach a fresh timing cache")
    if plan.startswith("A-"):
        inp.shape = SIZES[plan[2:]]
    for bounds in profiles(plan):
        profile = builder.create_optimization_profile()
        if profile is None:
            raise RuntimeError("Cannot create optimization profile")
        profile.set_shape(inp.name, *bounds)
        actual = [list(s) for s in profile.get_shape(inp.name)]
        if actual != bounds or config.add_optimization_profile(profile) < 0:
            raise ValueError(f"Could not create {plan} optimization profile")
    data = builder.build_serialized_network(network, config)
    if data is None:
        raise RuntimeError(f"TensorRT could not build {plan}")
    path = folder / f"{plan}.engine"
    path.write_bytes(bytes(data))
    elapsed = time.perf_counter() - start
    write(
        Path(f"{path}.json"),
        {
            "contract": declaration(plan),
            "engine_sha256": sha(path),
            "onnx_sha256": sha(graph),
            "build_seconds": elapsed,
            "plan_bytes": path.stat().st_size,
            "tensorrt": trt.__version__,
        },
    )
    print(f"{plan}: {elapsed:.1f}s, {path.stat().st_size:,} bytes", flush=True)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("folder", type=Path)
    args.add_argument("stage", choices=("export", *PLANS))
    opts = args.parse_args()
    opts.folder.mkdir(parents=True, exist_ok=True)
    if opts.stage == "export":
        export(opts.folder)
    else:
        build(opts.folder, opts.folder / "span.mixed.onnx", opts.stage)


if __name__ == "__main__":
    main()
