"""Generate small, redistribution-free 10-bit fixtures and deterministic RGB ONNX models."""

import subprocess
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from trtvideo.video.probe import probe_video

WIDTH, HEIGHT = 320, 192


def add_leading_cover(source: Path, output: Path) -> None:
    """Keep the original A/V packets, but make ffprobe enumerate the cover first."""
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(source),
            "-f",
            "lavfi",
            "-i",
            "color=red:s=64x64:d=0.04",
            "-map",
            "0:V:0",
            "-map",
            "1:v",
            "-map",
            "0:a",
            "-c",
            "copy",
            "-c:v:1",
            "mjpeg",
            "-disposition:v:1",
            "attached_pic",
            str(output),
        ],
        check=True,
    )

    def boxes(data):
        while data:
            size = int.from_bytes(data[:4], "big")
            assert 8 <= size <= len(data)
            yield data[4:8], data[:size]
            data = data[size:]

    # MOV writes cover art in moov/udta after the tracks regardless of -map order.
    # Reorder only children of moov; every media offset and box size stays valid.
    result = bytearray()
    for kind, box in boxes(output.read_bytes()):
        if kind == b"moov":
            children = sorted(
                boxes(box[8:]), key=lambda child: {b"mvhd": 0, b"udta": 1}.get(child[0], 2)
            )
            box = box[:8] + b"".join(child for _, child in children)
        result.extend(box)
    output.write_bytes(result)


def make_model(path: Path, *, scale: int = 1, half: bool = False) -> None:
    dtype = TensorProto.FLOAT16 if half else TensorProto.FLOAT
    src = helper.make_tensor_value_info("input", dtype, [1, 3, HEIGHT, WIDTH])
    dst = helper.make_tensor_value_info("output", dtype, [1, 3, HEIGHT * scale, WIDTH * scale])
    initializers = []
    if scale == 1:
        op = helper.make_node("Identity", ["input"], ["output"])
    else:
        initializers.append(
            numpy_helper.from_array(np.array([1, 1, scale, scale], dtype=np.float32), "scales")
        )
        op = helper.make_node(
            "Resize",
            ["input", "", "scales"],
            ["output"],
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        )
    model = helper.make_model(
        helper.make_graph([op], "hdr-reference", [src], [dst], initializers),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
    )
    onnx.save(model, path)


def planes(frame: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Repeated near-black, neutral and saturated samples, including adjacent 10-bit luma codes.
    y = (
        64 + (np.arange(WIDTH * HEIGHT, dtype=np.int32).reshape(HEIGHT, WIDTH) // 4 + frame) % 877
    ).astype("<u2")
    uv = np.full((HEIGHT // 2, WIDTH // 2), 512, dtype="<u2")
    u, v = uv.copy(), uv.copy()
    u[:16, :16], v[:16, :16] = 620, 420
    return y, u, v


def make_clip(path: Path, transfer: str, *, static: bool = True) -> None:
    params = "pools=1:frame-threads=1:bframes=0:repeat-headers=1:keyint=8:lossless=1"
    if static:
        params += (
            ":master-display=G(8500,39850)B(6550,2300)R(35400,14600)"
            "WP(15635,16450)L(10000000,1):max-cll=1000,300"
        )
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "yuv420p10le",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        "24",
        "-i",
        "pipe:0",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=0.5",
        "-vf",
        f"setparams=range=limited:color_primaries=bt2020:color_trc={transfer}:colorspace=bt2020nc,"
        r"setpts=PTS+if(gte(N\,6)\,1\,0)",
        "-fps_mode",
        "vfr",
        "-c:v",
        "libx265",
        "-x265-params",
        params,
        "-color_range",
        "tv",
        "-colorspace",
        "bt2020nc",
        "-color_primaries",
        "bt2020",
        "-color_trc",
        transfer,
        "-chroma_sample_location",
        "left",
        "-c:a",
        "aac",
        str(path),
    ]
    subprocess.run(
        command, input=b"".join(a.tobytes() for n in range(12) for a in planes(n)), check=True
    )
    info = probe_video(path)
    assert (info.codec_name, info.profile, info.pix_fmt) == ("hevc", "Main 10", "yuv420p10le"), info
    assert (info.color_primaries, info.color_transfer, info.color_space, info.color_range) == (
        "bt2020",
        transfer,
        "bt2020nc",
        "tv",
    ), info
