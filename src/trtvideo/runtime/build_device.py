"""Identity of the visible CUDA device used for a TensorRT build."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BuildDevice:
    gpu_uuid: str
    gpu_name: str
    gpu_compute_capability: str
    cuda_version: int
    tensorrt_version: str

    def metadata(self) -> dict[str, str | int]:
        return asdict(self)

    def matches(self, metadata: object) -> bool:
        return isinstance(metadata, dict) and all(
            metadata.get(key) == value for key, value in self.metadata().items()
        )


def inspect_build_device(gpu_id: int, *, select: bool = False) -> BuildDevice:
    import tensorrt as trt

    from trtvideo.runtime.cuda import build_device_identity, set_device

    if select:
        set_device(gpu_id)
    return build_device_identity(gpu_id, trt.__version__)
