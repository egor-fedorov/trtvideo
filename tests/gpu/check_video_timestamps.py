"""Opt-in end-to-end timeline regression using generated media and a small TRT engine."""

import json
import subprocess
import unittest
import weakref
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from check_binding_strides import _build_identity, trt
from matroska_fixture import make_matroska_pair
from sdr_fixtures import (
    make_multigop_clip,
    make_timing_clip,
    make_trimmed_mp4,
    make_truncated_clips,
)

from trtvideo.pipelines.config import ProcessConfig
from trtvideo.pipelines.nvcodec import NvcodecPipeline
from trtvideo.video.output.timed_track import TimedVideoTrack


def probe(path, stream, *, count_frames=False):
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                stream,
                "-show_packets",
                "-show_streams",
                *(["-count_frames"] if count_frames else []),
                "-show_data_hash",
                "sha256",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    info = data["streams"][0]
    base = Fraction(info["time_base"])
    packets = data["packets"]
    if info["codec_type"] == "video":
        packets = [packet for packet in packets if "D" not in packet["flags"]]
    last = max(packets, key=lambda p: int(p["pts"]))
    end = (int(last["pts"]) + int(last["duration"])) * base if "duration" in last else None
    return info, [(int(p["pts"]) * base, p["data_hash"]) for p in packets], end


def _luma(path: Path) -> np.ndarray:
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            path,
            "-an",
            "-vf",
            "extractplanes=y,scale=80:48:flags=area",
            "-fps_mode",
            "passthrough",
            "-enc_time_base:v",
            "1/90000",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    return np.frombuffer(data, np.uint8).reshape(-1, 80 * 48).astype(np.int16)


class VideoTimestampsTest(unittest.TestCase):
    def _check_display_order(self, source, engine, expected=None, *, full=False):
        _, video, end = probe(source, "v:0")
        audio_info, audio, _ = probe(source, "a:0")
        pts = sorted(t for t, _ in video)
        reference = _luma(source)
        if expected is None:
            # A stream-copy cut with B-frames can retain frames past the requested duration.
            expected = len(reference)
            self.assertGreater(expected, 3)
        self.assertEqual((len(pts), len(reference)), (expected, expected))
        for limit in (3, 0):
            with self.subTest(source=source.name, limit=limit):
                output = source.with_name("processed.mp4")
                config = ProcessConfig(
                    engine, source, output, max_frames=limit, bitrate_mbps=6, quiet=True
                )
                NvcodecPipeline(config).run()
                count = limit or expected
                info, frames, _ = probe(output, "v:0", count_frames=True)
                self.assertEqual(int(info["nb_read_frames"]), count)
                self.assertEqual([t for t, _ in frames], pts[:count])
                cutoff = pts[count] if limit else end
                # With a leading empty MP4 edit, ffprobe can estimate the last
                # packet duration from FPS. The track clock retains the exact cut.
                base = Fraction(info["time_base"])
                self.assertEqual(int(info["start_pts"]) * base, pts[0])
                self.assertEqual(int(info["duration_ts"]) * base, cutoff - pts[0])
                self.assertGreater(int(info["bit_rate"]), 0)
                self.assertEqual(info["pix_fmt"], "yuvj420p" if full else "yuv420p")
                self.assertEqual(info["color_range"], "pc" if full else "tv")
                for tag in ("color_space", "color_transfer", "color_primaries"):
                    self.assertEqual(info[tag], "bt709")
                _, copied, _ = probe(output, "a:0")
                expected_audio = [p for p in audio if not limit or p[0] < cutoff]
                # Matroska rounds AAC timestamps to milliseconds. MP4 uses sample ticks.
                tolerance = Fraction(audio_info["time_base"]) if source.suffix == ".mkv" else 0
                self.assertEqual(copied[0], expected_audio[0])
                for (ts, digest), (start, original) in zip(copied, expected_audio, strict=True):
                    self.assertEqual(digest, original)
                    self.assertLessEqual(abs(ts - start), tolerance)

                # Counts alone cannot detect reused NVDEC surfaces. Each lossy identity
                # frame must resemble its software decode more than either neighbour.
                decoded = _luma(output)
                self.assertEqual(len(decoded), count)
                error = np.abs(decoded - reference[:count]).mean(axis=1)
                self.assertLess(float(error.max()), 4)
                for offset in (-1, 1):
                    other = np.roll(reference[:count], offset, axis=0)
                    self.assertTrue(np.all(error < np.abs(decoded - other).mean(axis=1)))

    def test_matroska_first_gop_and_delayed_frames(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            engine = root / "identity.engine"
            _build_identity(engine, (1, 3, 192, 320), trt.float32)
            for name, duration, full, options in (
                ("short.mkv", 1, False, ("-bf", "3", "-g", "12")),
                ("offset.mkv", 1, True, ("-bf", "3", "-g", "12", "-output_ts_offset", "0.125")),
                ("default.mkv", 15, False, ()),
                ("control.mkv", 1, False, ("-bf", "0", "-g", "12")),
                ("control.mp4", 1, False, ("-bf", "3", "-g", "12")),
            ):
                source = root / name
                make_multigop_clip(source, duration, *options, full=full)
                self._check_display_order(source, engine, duration * 24, full=full)

    def test_mp4_edit_list_preroll(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            engine = root / "identity.engine"
            _build_identity(engine, (1, 3, 192, 320), trt.float16)
            for full in (False, True):
                source = root / f"source-{full}.mp4"
                make_multigop_clip(source, 2, "-bf", "0", "-g", "48", full=full)
                self._check_display_order(source, engine, 48, full=full)
                for skip in (6, 24):
                    trimmed = root / f"trim-{full}-{skip}.mp4"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-ss",
                            str(skip / 24),
                            "-i",
                            source,
                            "-c",
                            "copy",
                            trimmed,
                        ],
                        check=True,
                    )
                    self._check_display_order(trimmed, engine, 48 - skip, full=full)

    def test_trimmed_mp4_with_reordered_frames(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            engine = root / "identity.engine"
            _build_identity(engine, (1, 3, 192, 320), trt.float32)
            for rate, start, options, hevc in (
                ("24000/1001", "1.0", (), False),
                ("24000/1001", "1.0", (), True),
                ("30000/1001", "0.25", (), False),
                ("30", "0.25", (), False),
                ("24", "0.25", ("-t", "1.0"), False),
            ):
                with self.subTest(rate=rate, start=start, hevc=hevc):
                    source = root / f"cut-{rate.replace('/', '-')}-{hevc}.mp4"
                    make_trimmed_mp4(source, rate, start, *options, hevc=hevc)
                    self._check_display_order(source, engine)

    def test_unavailable_gpu_is_a_cli_error(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, engine, output = root / "in.mp4", root / "id.engine", root / "out.mp4"
            make_multigop_clip(source, 1)
            _build_identity(engine, (1, 3, 192, 320), trt.float32)
            output.write_bytes(b"previous")
            result = subprocess.run(
                [
                    "trtvideo",
                    "--engine",
                    engine,
                    "--input",
                    source,
                    "--output",
                    output,
                    "--max-frames",
                    "3",
                    "--gpu-id",
                    "99",
                    "--quiet",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertIn("ERROR: Cannot initialize GPU 99: cudaSetDevice failed", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(output.read_bytes(), b"previous")
            self.assertEqual(set(root.iterdir()), {source, engine, output})

    def test_native_encoder_failure_is_a_cli_error(self):
        import PyNvVideoCodec as nvc

        if nvc.GetEncoderCaps(gpuid=0, codec="h264").get("width_min", 0) <= 128:
            self.skipTest("Device does not report a minimum H.264 width above 128")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, engine, output = root / "tiny.mp4", root / "tiny.engine", root / "out.mp4"
            _build_identity(engine, (1, 3, 72, 128), trt.float32)
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=128x72:r=24:d=0.25",
                    "-c:v",
                    "libx264",
                    "-bf",
                    "0",
                    source,
                ],
                check=True,
            )
            result = subprocess.run(
                [
                    "trtvideo",
                    "--engine",
                    engine,
                    "--input",
                    source,
                    "--output",
                    output,
                    "--bitrate-mbps",
                    "2",
                    "--max-frames",
                    "3",
                    "--quiet",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("ERROR: NVENC initialization (128x72) failed:", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(output.exists())
            self.assertFalse(list(root.glob(".*.partial.*")))

    def test_incomplete_mp4_never_replaces_previous_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            engine, output = root / "identity.engine", root / "out.mp4"
            _build_identity(engine, (1, 3, 192, 320), trt.float32)
            for source in make_truncated_clips(root):
                with self.subTest(source=source.name):
                    output.write_bytes(b"previous")
                    result = root / "result.json"
                    cmd = [
                        "trtvideo",
                        "--engine",
                        engine,
                        "--input",
                        source,
                        "--output",
                        output,
                        "--bitrate-mbps",
                        "2",
                        "--quiet",
                    ]
                    failure = subprocess.run(
                        [*cmd, "--max-frames", "30", "--result-json", result],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertNotEqual(failure.returncode, 0)
                    self.assertIn("ERROR:", failure.stderr)
                    self.assertNotIn("Traceback", failure.stderr)
                    self.assertEqual(output.read_bytes(), b"previous")
                    self.assertFalse(result.exists())
                    self.assertFalse(list(root.glob(".*.partial.*")))
                    # The next decoded PTS is sufficient for a cut before the damage.
                    subprocess.run([*cmd, "--max-frames", "3"], check=True, timeout=60)
                    _, packets, end = probe(output, "v:0", count_frames=True)
                    self.assertEqual((len(packets), end), (3, Fraction(3, 24)))

    def test_completed_pipeline_does_not_keep_gpu_sessions_alive(self):
        class ObservedPipeline(NvcodecPipeline):
            def _setup_encoder(self, bitrate):
                super()._setup_encoder(bitrate)
                self.sessions = {
                    "decoder": weakref.ref(self._decoder_instance()),
                    "encoder": weakref.ref(self._encoder_instance()),
                    "runtime": weakref.ref(self._runtime()),
                }

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, _ = make_matroska_pair(root)
            engine = root / "identity.engine"
            _build_identity(engine, (1, 3, 192, 320), trt.float32)
            for case, limit in (("eof", 0), ("limit", 3), ("error", 0)):
                with self.subTest(case=case):
                    config = ProcessConfig(
                        engine,
                        source,
                        root / f"{case}.mp4",
                        max_frames=limit,
                        bitrate_mbps=2,
                        quiet=True,
                        result_json_path=root / f"{case}.result.json",
                        profile_json_path=root / f"{case}.profile.json",
                    )
                    pipeline = ObservedPipeline(config)
                    if case == "error":
                        with (
                            patch.object(
                                pipeline, "_process_frame", side_effect=ValueError("injected")
                            ),
                            self.assertRaisesRegex(ValueError, "injected"),
                        ):
                            pipeline.run()
                    else:
                        pipeline.run()
                        for path in (config.profile_json_path, config.result_json_path):
                            self.assertEqual(
                                json.loads(path.read_text())["processed_frames"], limit or 23
                            )

                    self.assertEqual(
                        [name for name, ref in pipeline.sessions.items() if ref() is not None], []
                    )
                    self.assertFalse(
                        any(fd.resolve() == source for fd in Path("/proc/self/fd").iterdir())
                    )

    def test_packet_failure_closes_track_and_allows_retry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, _ = make_matroska_pair(root)
            engine, output = root / "identity.engine", root / "output.mp4"
            _build_identity(engine, (1, 3, 192, 320), trt.float32)
            config = ProcessConfig(engine, source, output, max_frames=7, bitrate_mbps=2, quiet=True)
            output.write_bytes(b"previous output")
            retained = []
            write = TimedVideoTrack.write
            close = TimedVideoTrack.close

            def interrupt(track, packet, pts, duration):
                write(track, packet, pts, duration)
                raise RuntimeError("interrupted after muxing a packet")

            def failing_close(track):
                retained.append(track)
                close(track)
                raise OSError("injected trailer error")

            with (
                patch.object(TimedVideoTrack, "write", interrupt),
                patch.object(TimedVideoTrack, "close", failing_close),
                self.assertRaisesRegex(RuntimeError, "interrupted after muxing") as caught,
            ):
                NvcodecPipeline(config).run()
            self.assertIn("injected trailer error", " ".join(caught.exception.__notes__))
            self.assertEqual(output.read_bytes(), b"previous output")
            self.assertFalse(list(root.glob(".*.partial.*")))
            self.assertFalse(list(root.glob(".trtvideo-*")))
            self.assertEqual(len(retained), 1)
            self.assertIsNone(retained[0]._mux)

            NvcodecPipeline(config).run()
            info, packets, _ = probe(output, "v:0", count_frames=True)
            self.assertEqual(int(info["nb_read_frames"]), 7)
            _, original, _ = probe(source, "v:0")
            self.assertEqual([t for t, _ in packets], [t for t, _ in original[:7]])

    def test_incomplete_matroska_timing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            engine = root / "identity.engine"
            _build_identity(engine, (1, 3, 192, 320), trt.float32)
            for source in make_matroska_pair(root):
                _, video, end = probe(source, "v:0")
                _, audio, _ = probe(source, "a:0")
                pts = [t for t, _ in video]
                self.assertEqual(len(pts), 23)
                self.assertEqual(pts[7] - pts[6], Fraction(2, 25))
                self.assertEqual(end, pts[-1] + Fraction(1, 25))
                self.assertGreater(audio[-1][0], end)
                for limit in (7, None):
                    with self.subTest(source=source.name, limit=limit):
                        output = root / f"{source.stem}-{limit}.mp4"
                        subprocess.run(
                            [
                                "trtvideo",
                                "--engine",
                                str(engine),
                                "--input",
                                str(source),
                                "--output",
                                str(output),
                                "--bitrate-mbps",
                                "2",
                                *(["--max-frames", str(limit)] if limit else []),
                                "--quiet",
                            ],
                            check=True,
                            timeout=60,
                        )
                        info, actual, actual_end = probe(output, "v:0", count_frames=True)
                        self.assertEqual(int(info["nb_read_frames"]), len(pts[:limit]))
                        self.assertEqual([t for t, _ in actual], pts[:limit])
                        cutoff = pts[limit] if limit else end
                        self.assertEqual(actual_end, cutoff)
                        self.assertEqual(
                            int(info["duration_ts"]) * Fraction(info["time_base"]), cutoff - pts[0]
                        )
                        _, copied, _ = probe(output, "a:0")
                        expected_audio = [p for p in audio if limit is None or p[0] < cutoff]
                        self.assertEqual(copied, expected_audio)

    def test_lossy_mux_rejected_before_engine_initialization(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, output, engine = (
                root / "original.mkv",
                root / "existing.mp4",
                root / "unused.engine",
            )
            engine.touch()
            output.write_bytes(b"previous output")
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=s=64x64:r=24:d=0.25",
                    "-c:v",
                    "libx264",
                    "-disposition:v:0",
                    "original",
                    str(source),
                ],
                check=True,
            )
            failed = subprocess.run(
                [
                    "trtvideo",
                    "--engine",
                    str(engine),
                    "--input",
                    str(source),
                    "--output",
                    str(output),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("original=1", failed.stderr)
            self.assertNotIn("Initializing TensorRT", failed.stderr)
            self.assertEqual(output.read_bytes(), b"previous output")
            self.assertFalse(list(root.glob(".*.partial.*")))

    def test_gpu_timelines(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            engine = root / "identity.engine"
            _build_identity(engine, (1, 3, 192, 320), trt.float32)
            for name, rate, offset, bframes in [
                ("vfr", "24", "0", "0"),
                ("offset-b", "24", "0.041666667", "2"),
                ("cfr", "30000/1001", "0", "2"),
            ]:
                source = root / f"{name}.mp4"
                make_timing_clip(source, rate, offset, bframes, vfr=name != "cfr")
                if name == "vfr":
                    rotated = root / "portrait.mp4"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-display_rotation",
                            "90",
                            "-i",
                            str(source),
                            "-map",
                            "0",
                            "-c",
                            "copy",
                            str(rotated),
                        ],
                        check=True,
                    )
                    source = rotated
                source_v, packets, packet_end = probe(source, "v:0")
                _, audio, _ = probe(source, "a:0")
                pts = sorted(p[0] for p in packets)  # Input B-frames may arrive in decode order.
                end = pts[0] + int(source_v["duration_ts"]) * Fraction(source_v["time_base"])
                if end <= pts[-1]:
                    self.assertIsNotNone(packet_end)
                    end = packet_end
                if name == "vfr":
                    self.assertEqual((len(pts), end), (72, Fraction(95, 24)))
                cases = [
                    (1, "h264", "mp4"),
                    (0, "h264", "mp4"),
                    (49, "hevc", "mp4"),
                    (500, "hevc", "mp4"),
                    (0, "hevc", "mkv"),
                ]
                for limit, codec, ext in cases:
                    with self.subTest(source=name, limit=limit, codec=codec, container=ext):
                        output = root / f"out.{ext}"
                        subprocess.run(
                            [
                                "trtvideo",
                                "--engine",
                                str(engine),
                                "--input",
                                str(source),
                                "--output",
                                str(output),
                                "--bitrate-mbps",
                                "2",
                                "--codec",
                                codec,
                                *(["--max-frames", str(limit)] if limit else []),
                                "--quiet",
                            ],
                            check=True,
                        )
                        info, actual, _ = probe(output, "v:0")
                        tags = {k.lower(): v for k, v in info["tags"].items()}
                        self.assertEqual(
                            (tags["language"], tags["handler_name"]), ("ita", "Camera A")
                        )
                        self.assertEqual(
                            info.get("sample_aspect_ratio", "1:1"),
                            source_v.get("sample_aspect_ratio", "1:1"),
                        )
                        if name == "vfr":
                            self.assertTrue(
                                any(s.get("rotation") == 90 for s in info.get("side_data_list", []))
                            )
                        count = min(limit or len(pts), len(pts))
                        tolerance = Fraction(info["time_base"]) if ext == "mkv" else 0
                        self.assertEqual(len(actual), count)
                        for (time, _), expected in zip(actual, pts[:count], strict=True):
                            self.assertLessEqual(abs(time - expected), tolerance)
                        cutoff = pts[count] if count < len(pts) else end
                        if ext == "mp4":
                            self.assertEqual(
                                int(info["duration_ts"]) * Fraction(info["time_base"]),
                                cutoff - pts[0],
                            )
                            self.assertGreater(int(info["bit_rate"]), 0)
                        else:
                            hours, minutes, seconds = info["tags"]["DURATION"].split(":")
                            track_end = int(hours) * 3600 + int(minutes) * 60 + Fraction(seconds)
                            self.assertLessEqual(abs(track_end - cutoff), tolerance)
                        self.assertEqual(
                            (
                                info["codec_name"],
                                info["pix_fmt"],
                                info["color_range"],
                                info["color_space"],
                                info["color_transfer"],
                                info["color_primaries"],
                            ),
                            (codec, "yuv420p", "tv", "bt709", "bt709", "bt709"),
                        )
                        _, copied, _ = probe(output, "a:0")
                        expected_audio = [a for a in audio if not limit or a[0] < cutoff]
                        self.assertEqual([a[1] for a in copied], [a[1] for a in expected_audio])
                        for (time, _), (expected, _) in zip(copied, expected_audio, strict=True):
                            self.assertLessEqual(abs(time - expected), tolerance)
                        decoded = subprocess.run(
                            [
                                "ffmpeg",
                                "-v",
                                "error",
                                "-xerror",
                                "-i",
                                str(output),
                                "-fps_mode",
                                "passthrough",
                                "-enc_time_base:v",
                                info["time_base"],
                                "-f",
                                "null",
                                "-",
                            ],
                            check=True,
                            capture_output=True,
                        )
                        self.assertEqual(decoded.stderr, b"")

            raw = root / "without-pts.h264"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(root / "vfr.mp4"),
                    "-map",
                    "0:v",
                    "-c",
                    "copy",
                    "-f",
                    "h264",
                    str(raw),
                ],
                check=True,
            )
            existing = root / "existing.mp4"
            existing.write_bytes(b"previous output")
            failed = subprocess.run(
                [
                    "trtvideo",
                    "--engine",
                    str(engine),
                    "--input",
                    str(raw),
                    "--output",
                    str(existing),
                    "--bitrate-mbps",
                    "2",
                    "--quiet",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("no presentation timestamps", failed.stderr)
            self.assertEqual(existing.read_bytes(), b"previous output")
            self.assertFalse(list(root.glob(".*.partial.*")))


if __name__ == "__main__":
    unittest.main()
