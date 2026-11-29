"""Opt-in HDR acceptance. CPU reference values never use the production kernels."""

from __future__ import annotations

import json
import subprocess
import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import PyNvVideoCodec as nvc
from check_binding_strides import _copy_planes
from cuda.bindings import runtime as cudart
from hdr_fixtures import HEIGHT, WIDTH, make_clip, make_model, planes

from trtvideo.runtime.cvcuda_tensorrt import CvcudaTensorRTRuntime
from trtvideo.video.hdr import HLG, PQ, hdr_contract
from trtvideo.video.hevc_hdr import inspect_hdr
from trtvideo.video.nvcodec.hdr_processor import HdrFrameProcessor
from trtvideo.video.probe import probe_video


def command(*args: str | Path) -> bytes:
    proc = subprocess.run(args, capture_output=True)
    if proc.returncode:
        raise AssertionError(
            f"{args[0]} exited {proc.returncode}: {proc.stderr.decode(errors='replace')}"
        )
    return proc.stdout


def rgb_reference(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    # Left-sited chroma is co-sited horizontally and centred between luma rows.
    def upsample(plane: np.ndarray) -> np.ndarray:
        rows, cols = plane.shape
        horizontal = np.stack(
            [np.interp(np.arange(cols * 2) / 2, np.arange(cols), row) for row in plane]
        )
        return np.stack(
            [
                np.interp((np.arange(rows * 2) - 0.5) / 2, np.arange(rows), col)
                for col in horizontal.T
            ],
            axis=1,
        )

    luma = (y.astype(float) - 64) / 876
    cb, cr = [(upsample(plane) - 512) / 896 for plane in (u, v)]
    r, b = luma + 1.4746 * cr, luma + 1.8814 * cb
    return np.clip([r, (luma - 0.2627 * r - 0.0593 * b) / 0.678, b], 0, 1)


def pq_light(v: np.ndarray) -> np.ndarray:
    p = v ** (32 / 2523)
    return 10000 * (np.maximum(p - 3424 / 4096, 0) / (2413 / 128 - 2392 / 128 * p)) ** (
        16384 / 2610
    )


def light_reference(path: Path) -> tuple[int, int]:
    raw = command(
        "ffmpeg",
        "-v",
        "error",
        "-i",
        path,
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "yuv420p10le",
        "-f",
        "rawvideo",
        "-",
    )
    frames = np.frombuffer(raw, "<u2").reshape(-1, WIDTH * HEIGHT * 3 // 2)
    maxes, means = [], []
    for frame in frames:
        y, u, v = np.split(frame, [WIDTH * HEIGHT, WIDTH * HEIGHT * 5 // 4])
        rgb = rgb_reference(
            y.reshape(HEIGHT, WIDTH),
            u.reshape(HEIGHT // 2, WIDTH // 2),
            v.reshape(HEIGHT // 2, WIDTH // 2),
        )
        light = pq_light(rgb.max(axis=0))
        maxes.append(light.max())
        means.append(light.mean())
    return int(np.ceil(max(maxes))), int(np.ceil(max(means)))


def timeline(path: Path) -> list[Fraction]:
    probe = json.loads(
        command(
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts:stream=time_base",
            "-of",
            "json",
            path,
        )
    )
    base = Fraction(probe["streams"][0]["time_base"])
    return [int(p["pts"]) * base for p in probe["packets"]]


class HdrColorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        for name, transfer, scale in (("pq", PQ, 1), ("hlg", HLG, 2)):
            make_clip(cls.root / f"{name}.mp4", transfer, static=scale == 1)
            onnx = cls.root / f"{name}.onnx"
            make_model(onnx, scale=scale, half=scale == 2)
            command(
                "build-engine",
                onnx,
                "--model-color-domain",
                f"bt2020-{name}",
                "--model-color-domain",
                "sdr",
                "--quiet",
            )

    def test_native_p010_model_boundary(self) -> None:
        for name, dtype in (("pq", np.float32), ("hlg", np.float16)):
            with self.subTest(name=name):
                clip = self.root / f"{name}.mp4"
                model = CvcudaTensorRTRuntime(str(self.root / f"{name}.engine"), quiet=True)
                contract = hdr_contract(probe_video(str(clip)), "preserve", "hevc", clip)
                assert contract
                processor = HdrFrameProcessor(model, contract, 0)
                try:
                    dec = nvc.ThreadedDecoder(
                        str(clip),
                        2,
                        use_device_memory=True,
                        output_color_type=nvc.OutputColorType.NATIVE,
                    )
                    raw = dec.get_batch_frames(1)[0]
                    processor.preprocess(processor.wrap_surface(raw))
                    processor.infer()
                    processor.postprocess()
                    model.synchronize()
                    host = np.empty((1, 3, HEIGHT, WIDTH), dtype)
                    _copy_planes(model.gpu_input, host, upload=False)
                    y, u, v = planes(0)
                    np.testing.assert_allclose(
                        host[0],
                        rgb_reference(y, u, v),
                        rtol=0,
                        atol=0.00026 if dtype == np.float16 else 0.000001,
                    )
                    # Check every neutral ramp level before lossy encoding.
                    w, h = model.output_w, model.output_h
                    surface = np.empty((h * 3 // 2, w), np.uint16)
                    (status,) = cudart.cudaMemcpy2D(
                        surface.ctypes.data,
                        w * 2,
                        processor.out_ptr,
                        processor.out_pitch,
                        w * 2,
                        len(surface),
                        cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    )
                    self.assertEqual(status, cudart.cudaError_t.cudaSuccess)
                    self.assertTrue(np.all(surface % 64 == 0))
                    scale = w // WIDTH
                    ramp = (surface[:h:scale, ::scale] >> 6)[40:]
                    np.testing.assert_allclose(ramp, y[40:], rtol=0, atol=1)
                    self.assertGreater(len(np.unique(ramp)), 256)
                finally:
                    processor.close()

    def test_preserve_files(self) -> None:
        for name, container, frames in (("pq", "mp4", 9), ("hlg", "mkv", 12)):
            with self.subTest(name=name):
                clip = self.root / f"{name}.mp4"
                out = self.root / f"out-{name}.{container}"
                command(
                    "trtvideo",
                    "--engine",
                    self.root / f"{name}.engine",
                    "--input",
                    clip,
                    "--output",
                    out,
                    "--hdr-mode",
                    "preserve",
                    "--bitrate-mbps",
                    "10",
                    "--max-frames",
                    str(frames),
                    "--quiet",
                )
                info = probe_video(str(out))
                self.assertEqual(
                    (
                        info.profile,
                        info.pix_fmt,
                        info.color_transfer,
                        info.color_space,
                        info.color_primaries,
                        info.color_range,
                    ),
                    (
                        "Main 10",
                        "yuv420p10le",
                        PQ if name == "pq" else HLG,
                        "bt2020nc",
                        "bt2020",
                        "tv",
                    ),
                )
                self.assertEqual(info.width, WIDTH if name == "pq" else WIDTH * 2)
                stamp = timeline(out)
                self.assertEqual(len(stamp), frames)
                # Matroska represents this timeline on a millisecond clock.
                for got, wanted in zip(stamp, timeline(clip)[:frames], strict=True):
                    self.assertLessEqual(abs(got - wanted), info.time_base)
                audio = command(
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=codec_name",
                    "-of",
                    "csv=p=0",
                    out,
                )
                self.assertEqual(audio.strip(), b"aac")
                static = inspect_hdr(out, info.stream_side_data)
                self.assertEqual(static.mastering, inspect_hdr(clip).mastering)
                if name == "pq":
                    self.assertIsNotNone(static.light)
                    np.testing.assert_allclose(static.light, light_reference(out), rtol=0, atol=1)
                    self.assertNotEqual(static.light, (1000, 300))
                else:
                    self.assertIsNone(static.light)
