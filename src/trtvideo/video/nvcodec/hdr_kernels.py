"""CUDA module for the P010 operators."""

from trtvideo.video.nvcodec.kernel_module import KernelModule


class HdrKernels(KernelModule):
    def __init__(self, stream: int, device: int) -> None:
        super().__init__(stream, device, "p010.cu", cubin=False)
