from enum import Enum

from trtvideo.runtime.buffers import CudaArray, CudaBufferProvider
from trtvideo.video.nvcodec.encoder import NvencPacket

class MEDIA_FORMAT(Enum):
    MP4 = ...

class FFmpegMuxer:
    def __init__(
        self,
        file_path: str,
        media_format: MEDIA_FORMAT,
        codec: str,
        width: int,
        height: int,
        fps_num: int = 30,
        fps_den: int = 1,
        timebase_num: int = 1,
        timebase_den: int = 90000,
        extradata: bytes = b"",
    ) -> None: ...
    def Mux(
        self,
        data: bytes,
        pts: int,
        dts: int,
        duration: int,
        stream_index: int,
        is_key_frame: int,
        numb: int,
        /,
    ) -> bool: ...
    def Finalize(self) -> None: ...

class OutputColorType(Enum):
    NATIVE = 0
    RGB = 1
    RGBP = 2

class DecodedFrame:
    def getPTS(self) -> int: ...
    def __dlpack__(self, stream: int | None = None) -> object: ...

class ThreadedDecoder:
    def __init__(
        self,
        enc_file_path: str,
        buffer_size: int,
        gpu_id: int = 0,
        cuda_context: int = 0,
        cuda_stream: int = 0,
        use_device_memory: bool = True,
        max_width: int = 0,
        max_height: int = 0,
        need_scanned_stream_metadata: int = 0,
        decoder_cache_size: int = 4,
        output_color_type: OutputColorType = ...,
        start_frame: int = 0,
        enableDecodeStats: bool = False,
    ) -> None: ...
    def get_batch_frames(self, batch_size: int) -> list[DecodedFrame]: ...
    def end(self) -> None: ...

class NV_ENC_PIC_PARAMS:
    inputTimeStamp: int

class PyNvEncoder:
    def Encode(
        self, frame: CudaArray | CudaBufferProvider, picParams: NV_ENC_PIC_PARAMS = ...
    ) -> list[NvencPacket]: ...
    def EndEncode(self) -> list[NvencPacket]: ...

def CreateEncoder(
    width: int, height: int, fmt: str, usecpuinputbuffer: bool, **kwargs: str | int
) -> PyNvEncoder: ...
