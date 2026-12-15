"""Check SDR model and encoder samples independently of encoded-container signalling."""

import json
import subprocess
import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import cvcuda
import numpy as np
import PyNvVideoCodec as nvc
from check_binding_strides import _build_identity, _copy_planes, _finish_uploads, cudart, trt
from sdr_fixtures import make_raw_clip
from sdr_reference import MATRICES, boundary_errors, sample_boundaries

from trtvideo.runtime.cvcuda_tensorrt import CvcudaTensorRTRuntime
from trtvideo.video.color import SdrColorContract
from trtvideo.video.nvcodec.decoder import iter_locked_decode_frames
from trtvideo.video.nvcodec.frame_processor import NvcodecFrameProcessor
from trtvideo.video.nvcodec.sdr_processor import create_sdr_processor
from trtvideo.video.probe import probe_video


class SdrColorTest(unittest.TestCase):
    def test_vertical_chroma_edges_on_both_sdr_paths(self):
        h, w = 96, 128
        x = np.arange(w)
        cb = np.where(x[::2] < w // 2, 96, 160)
        nv12 = np.full((h * 3 // 2, w), 128, np.uint8)
        nv12[:h] = 126
        nv12[h:, ::2] = cb
        # Split an output pair. Sampling the left pixel would give 100, not 128.
        rgb = np.full((1, 3, h, w), 0.5, np.float32)
        blue = np.where(x < w // 2 + 1, 0.25, 0.75)
        rgb[0, 2] = blue
        expected_cb = np.interp(x[::2] + 0.5, x, 128 + 112 * (blue - 0.5))
        with TemporaryDirectory() as directory:
            engine = Path(directory, "identity.engine")
            _build_identity(engine, rgb.shape, trt.float32)
            runtime = CvcudaTensorRTRuntime(str(engine), quiet=True)
            for fused in (False, True):
                proc = create_sdr_processor(
                    runtime, gpu=0, color_spec_name="BT709", limited_range=True, try_fused=fused
                )
                try:
                    self.assertEqual(proc.backend, "fused-bt709-fp32" if fused else "cvcuda")
                    model, encoder = sample_boundaries(proc, nv12, rgb)
                finally:
                    proc.close()
                np.testing.assert_allclose(encoder[h, ::2], expected_cb, atol=2, rtol=0)
                for phase in (0.0, 0.5):
                    # Select the closest chroma site, breaking ties towards the left.
                    nearest = np.abs(x[:, None] - (x[::2] + phase)).argmin(axis=1)
                    expected_b = 255 * (110 / 219 + 2 * (1 - 0.0722) * (cb[nearest] - 128) / 224)
                    np.testing.assert_allclose(model[0, 2, 0] * 255, expected_b, atol=2, rtol=0)

    def test_fused_boundaries_match_cvcuda_exactly(self):
        h, w = 94, 130
        rng = np.random.default_rng(312)
        nv12 = rng.integers(0, 256, (h * 3 // 2, w), dtype=np.uint8)
        rgb = rng.uniform(-0.1, 1.1, (1, 3, h, w)).astype(np.float32)
        rgb[:, 0, :4] = ((np.arange(w) + 0.5) % 255) / 255
        with TemporaryDirectory() as directory:
            engine = Path(directory, "identity.engine")
            _build_identity(engine, rgb.shape, trt.float32)
            runtime = CvcudaTensorRTRuntime(str(engine), quiet=True)
            results = []
            for candidate in (False, True):
                proc = create_sdr_processor(
                    runtime, gpu=0, color_spec_name="BT709", limited_range=True, try_fused=candidate
                )
                try:
                    self.assertEqual(proc.backend, "fused-bt709-fp32" if candidate else "cvcuda")
                    results.append(sample_boundaries(proc, nv12, rgb, rowalign=256))
                    for diff in boundary_errors(
                        proc, matrix="BT709", limited=True, dtype=np.float32
                    ).values():
                        self.assertLessEqual(np.abs(diff).max(), 2)
                finally:
                    proc.close()
            for stock, fused in zip(*results, strict=True):
                self.assertEqual(stock.tobytes(), fused.tobytes())

    def test_full_range_h264_round_trip(self):
        self._h264_round_trip(full=True)

    def test_limited_bt709_fp32_round_trip(self):
        self._h264_round_trip(full=False)

    def _h264_round_trip(self, *, full):
        width, height = 320, 192
        levels = [0, 16, 128, 235, 255] if full else [16, 48, 128, 192, 235]
        frame = np.full((height * 3 // 2, width), 128, np.uint8)
        frame[:height] = np.repeat(levels, width // len(levels))

        def verify(path, count):
            info = probe_video(path)
            self.assertEqual(
                (info.pix_fmt, info.color_range), ("yuvj420p", "pc") if full else ("yuv420p", "tv")
            )
            self.assertEqual(
                (info.color_space, info.color_transfer, info.color_primaries), ("bt709",) * 3
            )
            self.assertGreater(info.video_bit_rate, 0)
            self.assertEqual(info.nb_frames, count)
            self.assertEqual(info.duration_ts * info.time_base, Fraction(count, 24))
            # Read native luma; converting to limited YUV here would hide clipping.
            raw = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    path,
                    "-vf",
                    "extractplanes=y",
                    "-f",
                    "rawvideo",
                    "-",
                ]
            )
            y = np.frombuffer(raw, np.uint8).reshape(count, height, width)
            centers = y[:, height // 2, width // 10 :: width // 5]
            np.testing.assert_allclose(centers, np.tile(levels, (count, 1)), atol=2, rtol=0)
            return subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "packet=pts_time,duration_time",
                    "-of",
                    "csv=p=0",
                    path,
                ]
            ).splitlines()

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, out, engine = root / "source.mp4", root / "out.mp4", root / "identity.engine"
            make_raw_clip(source, width, height, frame.tobytes() * 6, full=full)
            source_times = verify(source, 6)
            _build_identity(engine, (1, 3, height, width), trt.float32)
            subprocess.run(
                [
                    "trtvideo",
                    "--engine",
                    engine,
                    "--input",
                    source,
                    "--output",
                    out,
                    "--codec",
                    "h264",
                    "--bitrate-mbps",
                    "8",
                    "--max-frames",
                    "4",
                    "--benchmark-lifecycle-json",
                    root / "lifecycle.json",
                    "--quiet",
                ],
                check=True,
            )
            self.assertEqual(verify(out, 4), source_times[:4])
            conversion = json.loads((root / "lifecycle.json").read_text())["sdr_conversion"]
            if full:
                self.assertEqual(
                    conversion,
                    {"backend": "cvcuda", "fallback_reason": "full-range", "nvrtc_version": None},
                )
            else:
                self.assertEqual(conversion["backend"], "fused-bt709-fp32")
                self.assertRegex(conversion["nvrtc_version"], r"^\d+\.\d+$")
                self.assertIsNone(conversion["fallback_reason"])

    def test_sdr_boundaries(self):
        shape = (1, 3, 94, 130)
        with TemporaryDirectory() as directory:
            engine = Path(directory, "identity.engine")
            for binding in (trt.float32, trt.float16):
                _build_identity(engine, shape, binding)
                runtime = CvcudaTensorRTRuntime(str(engine), quiet=True)
                for matrix in MATRICES:
                    for limited in (False, True):
                        with self.subTest(binding=binding, matrix=matrix, limited=limited):
                            processor = NvcodecFrameProcessor(
                                runtime, color_spec_name=matrix, limited_range=limited
                            )
                            errors = boundary_errors(
                                processor, matrix=matrix, limited=limited, dtype=trt.nptype(binding)
                            )
                            for channel, diff in errors.items():
                                self.assertLessEqual(np.abs(diff).max(), 2, channel)

    def test_decoded_surfaces_are_ready_across_batches(self):
        for fused in (False, True):
            with self.subTest(fused=fused):
                self._check_decode_batches(fused)

    def _check_decode_batches(self, fused):
        width, height = 128, 96
        levels = [32 + 8 * i for i in range(17)]
        yuv = np.full((len(levels), height * 3 // 2, width), 128, dtype=np.uint8)
        for frame, level in zip(yuv, levels, strict=True):
            frame[:height] = level
        with TemporaryDirectory() as directory:
            source = Path(directory, "gray.mp4")
            make_raw_clip(source, width, height, yuv.tobytes(), full=False)
            shape = (1, 3, height, width)
            engine = Path(directory, "identity.engine")
            _build_identity(engine, shape, trt.float32)
            runtime = CvcudaTensorRTRuntime(str(engine), quiet=True)
            processor = create_sdr_processor(
                runtime, gpu=0, color_spec_name="BT709", limited_range=True, try_fused=fused
            )
            self.addCleanup(processor.close)
            self.assertEqual(processor.backend, "fused-bt709-fp32" if fused else "cvcuda")
            actual = np.empty(shape, dtype=np.float32)
            snapshots = [
                cvcuda.Tensor(shape, cvcuda.Type.F32, layout="NCHW", rowalign=1) for _ in levels
            ]
            decoder = nvc.ThreadedDecoder(
                str(source),
                buffer_size=8,
                gpu_id=0,
                cuda_context=0,
                cuda_stream=0,
                use_device_memory=True,
                output_color_type=nvc.OutputColorType.NATIVE,
            )
            frames = iter_locked_decode_frames(
                decoder.get_batch_frames, batch_size=8, release_batch=runtime.synchronize
            )
            try:
                for frame, snapshot in zip(frames, snapshots, strict=True):
                    model_input = processor.preprocess(processor.wrap_surface(frame))
                    # Snapshot on the consumer stream, without a host wait between frames.
                    (status,) = cudart.cudaMemcpyAsync(
                        snapshot.cuda().__cuda_array_interface__["data"][0],
                        model_input.cuda().__cuda_array_interface__["data"][0],
                        actual.nbytes,
                        cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
                        runtime.stream_handle,
                    )
                    self.assertEqual(status, cudart.cudaError_t.cudaSuccess)
            finally:
                frames.close()
                decoder.end()
            for snapshot, level in zip(snapshots, levels, strict=True):
                _copy_planes(snapshot, actual, upload=False)
                np.testing.assert_allclose(actual * 255, (level - 16) * 255 / 219, rtol=0, atol=2)

    def test_model_input(self):
        patches = [(16, 128, 128), (235, 128, 128), (128, 180, 100), (92, 85, 215)]
        width, height = 64, 32
        nv12 = np.empty((height * 3 // 2, width), dtype=np.uint8)
        for idx, (y, u, v) in enumerate(patches):
            patch = nv12[:, idx * 16 : idx * 16 + 16]
            patch[:height] = y
            patch[height:, ::2] = u
            patch[height:, 1::2] = v
        with TemporaryDirectory() as directory:
            engine = Path(directory, "identity.engine")
            shape = (1, 3, height, width)
            _build_identity(engine, shape, trt.float32)
            runtime = CvcudaTensorRTRuntime(str(engine), quiet=True)
            src = cvcuda.Tensor((1, *nv12.shape, 1), cvcuda.Type.U8, layout="NHWC", rowalign=1)
            ptr = src.cuda().__cuda_array_interface__["data"][0]
            (status,) = cudart.cudaMemcpy(
                ptr, nv12.ctypes.data, nv12.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
            )
            self.assertEqual(status, cudart.cudaError_t.cudaSuccess)
            _finish_uploads()
            for matrix, kr, kb in (
                ("bt470bg", 0.299, 0.114),
                ("bt709", 0.2126, 0.0722),
                ("bt2020nc", 0.2627, 0.0593),
            ):
                for limited in (False, True):
                    with self.subTest(matrix=matrix, limited=limited):
                        contract = SdrColorContract(
                            "tv" if limited else "pc", matrix, "bt709", "bt709"
                        )
                        processor = NvcodecFrameProcessor(
                            runtime,
                            color_spec_name=contract.cvcuda_spec_name,
                            limited_range=limited,
                        )
                        processor.preprocess(src)
                        runtime.synchronize()
                        actual = np.empty(shape, dtype=np.float32)
                        _copy_planes(runtime.gpu_input, actual, upload=False)
                        for idx, (y, u, v) in enumerate(patches):
                            lum = (y - 16) * 255 / 219 if limited else y
                            cb = (u - 128) * (255 / 224 if limited else 1)
                            cr = (v - 128) * (255 / 224 if limited else 1)
                            r = lum + 2 * (1 - kr) * cr
                            b = lum + 2 * (1 - kb) * cb
                            g = (lum - kr * r - kb * b) / (1 - kr - kb)
                            expected = np.rint(np.clip([r, g, b], 0, 255))
                            np.testing.assert_allclose(
                                actual[0, :, 8, 16 * idx + 8] * 255, expected, rtol=0, atol=2
                            )

    def test_publication_and_early_rejection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            engine = root / "identity.engine"
            _build_identity(engine, (1, 3, 192, 320), trt.float32)
            for matrix, location in (
                ("bt2020nc", "left"),
                ("bt709", "center"),
                ("smpte240m", "left"),
            ):
                source = root / f"{matrix}.mp4"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "testsrc2=size=320x192:rate=24",
                        "-vf",
                        f"setparams=range=limited:colorspace={matrix}",
                        "-frames:v",
                        "8",
                        "-c:v",
                        "libx264",
                        "-colorspace",
                        matrix,
                        "-chroma_sample_location",
                        location,
                        "-color_range",
                        "tv",
                        str(source),
                    ],
                    check=True,
                )
                info = probe_video(source)
                self.assertEqual((info.color_space, info.chroma_location), (matrix, location))
                for codec in ("h264", "hevc"):
                    output = root / "out.mp4"
                    output.write_bytes(b"previous output")
                    proc = subprocess.run(
                        [
                            "trtvideo",
                            "--engine",
                            str(engine),
                            "--input",
                            str(source),
                            "--output",
                            str(output),
                            "--codec",
                            codec,
                            "--bitrate-mbps",
                            "2",
                            "--max-frames",
                            "4",
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if matrix == "smpte240m":
                        self.assertNotEqual(proc.returncode, 0)
                        self.assertIn(matrix, proc.stderr)
                        self.assertNotIn("Initializing TensorRT", proc.stderr)
                        self.assertEqual(output.read_bytes(), b"previous output")
                        continue
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    raw = root / f"{matrix}.{codec}"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-i",
                            str(output),
                            "-c:v",
                            "copy",
                            "-f",
                            codec,
                            str(raw),
                        ],
                        check=True,
                    )
                    for path in (output, raw):
                        probe = subprocess.check_output(
                            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
                        )
                        stream = json.loads(probe)["streams"][0]
                        self.assertEqual(stream["chroma_location"], "center")
                        self.assertEqual(
                            (stream["color_space"], stream["color_range"]), (matrix, "tv")
                        )


if __name__ == "__main__":
    unittest.main()
