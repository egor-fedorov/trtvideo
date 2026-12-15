"""Opt-in HDR acceptance. CPU reference values never use the production kernels."""

from __future__ import annotations

import json
import subprocess
import unittest
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cvcuda
import numpy as np
import PyNvVideoCodec as nvc
from check_binding_strides import _copy_planes, _finish_uploads
from cuda.bindings import runtime as cudart
from hdr_fixtures import HEIGHT, WIDTH, add_leading_cover, make_clip, make_model, planes

from trtvideo.pipelines.config import PipelineError, ProcessConfig
from trtvideo.pipelines.nvcodec import NvcodecPipeline
from trtvideo.runtime.cleanup import release_after
from trtvideo.runtime.cvcuda_tensorrt import CvcudaTensorRTRuntime
from trtvideo.video.color import ColorContractError
from trtvideo.video.hdr import HLG, PQ, hdr_contract
from trtvideo.video.hevc_hdr import StaticHdr, inspect_hdr, with_static_sei
from trtvideo.video.nvcodec.hdr_processor import HdrFrameProcessor, surface_layout
from trtvideo.video.probe import last_frame_end, probe_video


def command(*args: str | Path) -> bytes:
    proc = subprocess.run(args, capture_output=True)
    if proc.returncode:
        raise AssertionError(
            f"{args[0]} exited {proc.returncode}: {proc.stderr.decode(errors='replace')}"
        )
    return proc.stdout


def rgb_reference(
    y: np.ndarray, u: np.ndarray, v: np.ndarray, *, full=False, top=False
) -> np.ndarray:
    # Chroma is co-sited horizontally; its vertical position depends on the SPS.
    def upsample(plane: np.ndarray) -> np.ndarray:
        rows, cols = plane.shape
        horizontal = np.stack(
            [np.interp(np.arange(cols * 2) / 2, np.arange(cols), row) for row in plane]
        )
        return np.stack(
            [
                np.interp((np.arange(rows * 2) - (0 if top else 0.5)) / 2, np.arange(rows), col)
                for col in horizontal.T
            ],
            axis=1,
        )

    luma = (y.astype(float) - (0 if full else 64)) / (1023 if full else 876)
    cb, cr = [(upsample(plane) - 512) / (1023 if full else 896) for plane in (u, v)]
    r, b = luma + 1.4746 * cr, luma + 1.8814 * cb
    return np.clip([r, (luma - 0.2627 * r - 0.0593 * b) / 0.678, b], 0, 1)


def pq_light(v: np.ndarray) -> np.ndarray:
    p = v ** (32 / 2523)
    return 10000 * (np.maximum(p - 3424 / 4096, 0) / (2413 / 128 - 2392 / 128 * p)) ** (
        16384 / 2610
    )


def encoder_reference(rgb: np.ndarray, *, sdr: bool, full: bool, top: bool) -> np.ndarray:
    """Separable, edge-replicated chroma filter at the output's signalled centre."""
    r, g, b = np.clip(rgb[0].astype(np.float64), 0, 1)
    kr, kb = (0.2126, 0.0722) if sdr else (0.2627, 0.0593)
    luma = kr * r + (1 - kr - kb) * g + kb * b
    cspan, centre = (224, 128) if sdr else (1023 if full else 896, 512)
    yspan, black = (219, 16) if sdr else (1023 if full else 876, 0 if full else 64)

    def subsample(c):
        x = np.pad(c, ((0, 0), (1, 1)), mode="edge")
        x = (x[:, :-2:2] + 2 * x[:, 1:-1:2] + x[:, 2::2]) / 4
        if top:
            y = np.pad(x, ((1, 1), (0, 0)), mode="edge")
            return (y[:-2:2] + 2 * y[1:-1:2] + y[2::2]) / 4
        return (x[::2] + x[1::2]) / 2

    uv = np.stack(
        [subsample((b - luma) / (2 * (1 - kb))), subsample((r - luma) / (2 * (1 - kr)))], axis=-1
    )
    codes = np.vstack([black + yspan * luma, (centre + cspan * uv).reshape(-1, luma.shape[1])])
    return np.rint(np.clip(codes, 0, 255 if sdr else 1023))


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


def sdr_reference(rgb: np.ndarray, hlg: bool, peak: int) -> np.ndarray:
    """Double-precision BT.2100 display light -> BT.2390 maxRGB -> R'G'B'709."""

    def pq(light):
        p = (light / 10000) ** (2610 / 16384)
        return ((3424 + 2413 * 32 * p) / (4096 + 2392 * 32 * p)) ** (2523 / 32)

    if hlg:
        scene = np.where(
            rgb <= 0.5, rgb**2 / 3, (np.exp((rgb - 0.55991073) / 0.17883277) + 0.28466892) / 12
        )
        luminance = np.einsum("c,chw->hw", [0.2627, 0.678, 0.0593], scene)
        linear = 1000 * scene * luminance**0.2
    else:
        linear = pq_light(rgb)
    signal = linear.max(axis=0)
    span = pq(peak) - pq(0)
    x = np.clip((pq(signal) - pq(0)) / span, 0, 1)
    white = (pq(100) - pq(0)) / span
    k = 1.5 * white - 0.5
    t = np.clip((x - k) / (1 - k), 0, 1)
    # Cubic with slope 1 at the knee and slope 0 at target white.
    a, b = white - k, 1 - k
    mapped = np.where(x <= k, x, k + b * t + (3 * a - 2 * b) * t**2 + (b - 2 * a) * t**3)
    gain = np.divide(
        pq_light(pq(0) + mapped * span), signal, out=np.zeros_like(signal), where=signal > 0
    )
    mat = [
        [1.660491, -0.587641, -0.072850],
        [-0.124550, 1.132900, -0.008350],
        [-0.018151, -0.100579, 1.118730],
    ]
    sdr = np.clip(np.einsum("ij,jhw->ihw", mat, linear) * gain / 100, 0, 1)
    return np.where(sdr < 0.018, 4.5 * sdr, 1.099 * sdr**0.45 - 0.099)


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

    def test_encoder_chroma_siting(self) -> None:
        for name, dtype in (("pq", np.float32), ("hlg", np.float16)):
            clip = self.root / f"{name}.mp4"
            info = probe_video(str(clip))
            model = CvcudaTensorRTRuntime(str(self.root / f"{name}.engine"), quiet=True)
            w, h = model.output_w, model.output_h
            rgb = np.random.default_rng(5152).uniform(-0.1, 1.1, (1, 3, h, w)).astype(dtype)
            _copy_planes(model.gpu_output, rgb, upload=True)
            for mode, location, color_range in product(
                ("preserve", "tonemap"), ("left", "topleft"), ("tv", "pc")
            ):
                with self.subTest(name=name, mode=mode, location=location, range=color_range):
                    source = replace(info, color_range=color_range, chroma_location=location)
                    contract = hdr_contract(source, mode, "hevc", clip)
                    assert contract
                    proc = HdrFrameProcessor(model, contract, 0)
                    sdr = mode == "tonemap"
                    try:
                        proc.postprocess()
                        model.synchronize()
                        host = np.empty((h * 3 // 2, w), np.uint8 if sdr else np.uint16)
                        row = host.strides[0]
                        (status,) = cudart.cudaMemcpy2D(
                            host.ctypes.data,
                            row,
                            proc.out_ptr,
                            proc.out_pitch,
                            row,
                            len(host),
                            cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                        )
                        self.assertEqual(status, cudart.cudaError_t.cudaSuccess)
                    finally:
                        proc.close()
                    if not sdr:
                        self.assertTrue(np.all(host % 64 == 0))
                        host >>= 6
                    expected = encoder_reference(
                        rgb,
                        sdr=sdr,
                        full=not sdr and color_range == "pc",
                        top=not sdr and location == "topleft",
                    )
                    np.testing.assert_allclose(host, expected, rtol=0, atol=1)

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
                    with release_after(dec.end):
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

    def test_full_range_top_left_and_padded_pitch(self) -> None:
        info = replace(
            probe_video(str(self.root / "pq.mp4")), color_range="pc", chroma_location="topleft"
        )
        contract = hdr_contract(info, "preserve", "hevc", self.root / "out.mp4")
        assert contract
        model = CvcudaTensorRTRuntime(str(self.root / "pq.engine"), quiet=True)
        proc = HdrFrameProcessor(model, contract, 0)
        try:
            y, u, v = planes(0)
            y = np.arange(WIDTH * HEIGHT, dtype=np.uint16).reshape(HEIGHT, WIDTH) % 1024
            host = np.vstack((y, np.stack((u, v), axis=2).reshape(HEIGHT // 2, WIDTH))) << 6
            source = cvcuda.Tensor(
                (HEIGHT * 3 // 2, WIDTH, 1), cvcuda.Type.U16, layout="HWC", rowalign=1024
            )
            ptr, pitch = surface_layout(source, WIDTH, HEIGHT, 2)
            self.assertGreater(pitch, WIDTH * 2)
            (status,) = cudart.cudaMemcpy2D(
                ptr,
                pitch,
                host.ctypes.data,
                WIDTH * 2,
                WIDTH * 2,
                len(host),
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
            )
            self.assertEqual(status, cudart.cudaError_t.cudaSuccess)
            _finish_uploads()
            proc.preprocess(source)
            model.synchronize()
            actual = np.empty((1, 3, HEIGHT, WIDTH), np.float32)
            _copy_planes(model.gpu_input, actual, upload=False)
            np.testing.assert_allclose(
                actual[0], rgb_reference(y, u, v, full=True, top=True), rtol=0, atol=1e-6
            )
            with self.assertRaises(ColorContractError):
                surface_layout(source, WIDTH, HEIGHT, 1)
        finally:
            proc.close()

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

    def test_tonemap_before_model(self) -> None:
        rgb = rgb_reference(*planes(0))
        for name, dtype, peak in (("pq", np.float32, 4000), ("hlg", np.float16, 1000)):
            with self.subTest(name=name):
                clip = self.root / f"{name}.mp4"
                model = CvcudaTensorRTRuntime(str(self.root / f"{name}.engine"), quiet=True)
                contract = hdr_contract(probe_video(str(clip)), "tonemap", "h264", clip)
                assert contract
                processor = HdrFrameProcessor(model, contract, 0, source_peak=peak)
                try:
                    dec = nvc.ThreadedDecoder(
                        str(clip),
                        2,
                        use_device_memory=True,
                        output_color_type=nvc.OutputColorType.NATIVE,
                    )
                    with release_after(dec.end):
                        raw = dec.get_batch_frames(1)[0]
                        processor.preprocess(processor.wrap_surface(raw))
                        model.synchronize()
                    host = np.empty((1, 3, HEIGHT, WIDTH), dtype)
                    _copy_planes(model.gpu_input, host, upload=False)
                    expected = sdr_reference(rgb, name == "hlg", peak)
                    np.testing.assert_allclose(host[0], expected, rtol=0, atol=0.0008)
                    self.assertGreater(np.abs(host[0] - rgb).max(), 0.1)
                finally:
                    processor.close()

    def test_tonemap_files(self) -> None:
        for name, codec in (("pq", "h264"), ("hlg", "hevc")):
            with self.subTest(name=name):
                clip = self.root / f"{name}.mp4"
                out = self.root / f"tone-{name}.mp4"
                command(
                    "trtvideo",
                    "--engine",
                    self.root / f"{name}.engine",
                    "--input",
                    clip,
                    "--output",
                    out,
                    "--hdr-mode",
                    "tonemap",
                    "--codec",
                    codec,
                    "--bitrate-mbps",
                    "10",
                    "--max-frames",
                    "9",
                    "--quiet",
                )
                info = probe_video(str(out))
                self.assertEqual(
                    (
                        info.codec_name,
                        info.pix_fmt,
                        info.color_range,
                        info.color_primaries,
                        info.color_space,
                        info.color_transfer,
                    ),
                    (codec, "yuv420p", "tv", "bt709", "bt709", "bt709"),
                )
                self.assertEqual(timeline(out), timeline(clip)[:9])
                probe = command(
                    "ffprobe", "-v", "error", "-show_frames", "-show_streams", "-of", "json", out
                )
                self.assertNotIn(b"Mastering display metadata", probe)
                self.assertNotIn(b"Content light level metadata", probe)

    def test_missing_final_color_tags_do_not_replace_output(self) -> None:
        out = self.root / "guarded.mp4"
        out.write_bytes(b"previous output")

        def missing_primaries(path):
            return replace(probe_video(path), color_primaries=None)

        for mode, codec, error in (
            ("preserve", "hevc", "explicit BT.2020"),
            ("tonemap", "h264", "limited-range 8-bit SDR"),
        ):
            with self.subTest(mode=mode):
                config = ProcessConfig(
                    self.root / "pq.engine",
                    self.root / "pq.mp4",
                    out,
                    hdr_mode=mode,
                    codec=codec,
                    bitrate_mbps=10,
                    max_frames=3,
                    quiet=True,
                )
                with (
                    patch("trtvideo.video.output.timed_track.probe_video", missing_primaries),
                    self.assertRaisesRegex(PipelineError, error),
                ):
                    NvcodecPipeline(config).run()
                self.assertEqual(out.read_bytes(), b"previous output")

    def test_cover_before_hdr_video(self) -> None:
        original = self.root / "pq.mp4"
        covered = self.root / "cover-first.mp4"
        add_leading_cover(original, covered)

        def inventory(path):
            streams = json.loads(
                command("ffprobe", "-v", "error", "-show_streams", "-of", "json", path)
            )["streams"]
            return [(s["codec_name"], s["disposition"]["attached_pic"]) for s in streams]

        self.assertEqual(inventory(covered), [("mjpeg", 1), ("hevc", 0), ("aac", 0)])
        info = probe_video(covered)
        self.assertEqual((info.width, info.height, info.nb_frames), (WIDTH, HEIGHT, 12))
        self.assertEqual(inspect_hdr(covered), inspect_hdr(original))

        packets = json.loads(
            command(
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "V:0",
                "-show_entries",
                "packet=pts,duration",
                "-of",
                "json",
                covered,
            )
        )["packets"]
        last = max(packets, key=lambda packet: packet["pts"])
        self.assertEqual(
            last_frame_end(covered, replace(info, duration_ts=None), last["pts"]),
            last["pts"] + last["duration"],
        )

        hashes = []
        for source in (original, covered):
            out = self.root / f"{source.stem}-without-cover.mp4"
            command(
                "trtvideo",
                "--engine",
                self.root / "pq.engine",
                "--input",
                source,
                "--output",
                out,
                "--hdr-mode",
                "preserve",
                "--codec",
                "hevc",
                "--max-frames",
                "9",
                "--bitrate-mbps",
                "10",
                "--quiet",
            )
            self.assertEqual(inventory(out), [("hevc", 0), ("aac", 0)])
            result = probe_video(out)
            self.assertEqual(
                (
                    result.width,
                    result.height,
                    result.nb_frames,
                    result.pix_fmt,
                    result.color_range,
                    result.color_space,
                    result.color_transfer,
                    result.color_primaries,
                ),
                (WIDTH, HEIGHT, 9, "yuv420p10le", "tv", "bt2020nc", PQ, "bt2020"),
            )
            self.assertGreater(result.video_bit_rate, 0)
            self.assertEqual(timeline(out), timeline(original)[:9])
            self.assertEqual(inspect_hdr(out).mastering, inspect_hdr(original).mastering)
            hashes.append(
                command(
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    out,
                    "-map",
                    "0:V:0",
                    "-map",
                    "0:a:0",
                    "-c",
                    "copy",
                    "-f",
                    "framehash",
                    "-",
                )
            )
        self.assertEqual(hashes[0], hashes[1])

    def test_chroma_location_and_sar_in_hevc_bitstream(self) -> None:
        clip = self.root / "topleft.mp4"
        command(
            "ffmpeg",
            "-v",
            "error",
            "-i",
            self.root / "pq.mp4",
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-bsf:v",
            "hevc_metadata=chroma_sample_loc_type=2:sample_aspect_ratio=4/3",
            "-aspect",
            "20:9",
            clip,
        )
        source = probe_video(clip)
        self.assertEqual((source.chroma_location, source.geometry.sar), ("topleft", Fraction(4, 3)))
        for mode, location in (("preserve", "topleft"), ("tonemap", "left")):
            with self.subTest(mode=mode):
                out = self.root / f"{mode}-chroma.mp4"
                raw = out.with_suffix(".hevc")
                command(
                    "trtvideo",
                    "--engine",
                    self.root / "pq.engine",
                    "--input",
                    clip,
                    "--output",
                    out,
                    "--hdr-mode",
                    mode,
                    "--codec",
                    "hevc",
                    "--max-frames",
                    "3",
                    "--bitrate-mbps",
                    "10",
                    "--quiet",
                )
                command("ffmpeg", "-v", "error", "-i", out, "-map", "0:v:0", "-c:v", "copy", raw)
                for path in (out, raw):
                    observed = probe_video(path)
                    self.assertEqual(
                        (observed.chroma_location, observed.geometry.sar),
                        (location, source.geometry.sar),
                    )
                self.assertEqual(timeline(out), timeline(clip)[:3])

    def test_frame_limit_does_not_hide_late_static_hdr(self) -> None:
        original = self.root / "pq.mp4"
        clean = command(
            "ffmpeg",
            "-v",
            "error",
            "-i",
            original,
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-bsf:v",
            "hevc_mp4toannexb,filter_units=remove_types=39|40",
            "-f",
            "hevc",
            "-",
        )
        master = inspect_hdr(original).mastering
        self.assertIsNotNone(master)
        expected = StaticHdr(master)
        out = self.root / "prefix.mp4"
        config = ProcessConfig(
            self.root / "pq.engine",
            self.root / "late.mp4",
            out,
            hdr_mode="preserve",
            codec="hevc",
            max_frames=3,
            bitrate_mbps=10,
            quiet=True,
        )

        def make_source(first: bytes, second: bytes) -> None:
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-r",
                    "24",
                    "-f",
                    "hevc",
                    "-i",
                    "pipe:0",
                    "-c:v",
                    "copy",
                    str(config.input_path),
                ],
                input=first + second,
                check=True,
            )

        # All 12 pictures in the first segment precede the first mastering message.
        make_source(clean, with_static_sei(clean, expected))
        with (
            patch.object(HdrFrameProcessor, "measure_light", side_effect=AssertionError),
            patch("trtvideo.pipelines.nvcodec.signal_static_hdr", side_effect=AssertionError),
        ):
            NvcodecPipeline(config).run()
        self.assertEqual(inspect_hdr(out), expected)
        self.assertEqual(timeline(out), timeline(config.input_path)[:3])

        before = out.read_bytes()
        make_source(
            with_static_sei(clean, StaticHdr(master, (1000, 300))),
            with_static_sei(clean, StaticHdr(master, (700, 100))),
        )
        with self.assertRaisesRegex(PipelineError, "Conflicting or changing static HDR"):
            NvcodecPipeline(config).run()
        self.assertEqual(out.read_bytes(), before)

    def test_wrong_domain_does_not_replace_output(self) -> None:
        out = self.root / "previous.mp4"
        out.write_bytes(b"previous output")
        result = subprocess.run(
            [
                "trtvideo",
                "--input",
                self.root / "hlg.mp4",
                "--engine",
                self.root / "pq.engine",
                "--hdr-mode",
                "preserve",
                "--output",
                out,
            ],
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"bt2020-hlg", result.stderr)
        self.assertEqual(out.read_bytes(), b"previous output")


if __name__ == "__main__":
    unittest.main()
