"""Write a timed video-only track, then stream-copy it alongside source streams."""

from __future__ import annotations

import subprocess
from fractions import Fraction
from math import lcm
from pathlib import Path

from trtvideo.video.geometry import DEFAULT_GEOMETRY, DisplayGeometry
from trtvideo.video.metadata import (
    EMPTY_TRACK_PROPERTIES,
    ContainerMetadata,
    VideoMetadata,
    VideoTrackProperties,
)
from trtvideo.video.nvcodec.encoder import NvencPacket
from trtvideo.video.output.preservation import (
    MediaPreservationError,
    build_ffmpeg_stream_copy_args,
    muxed_track_properties,
    output_muxer,
    rotation_args,
    verify_video_track,
    video_track_args,
)
from trtvideo.video.probe import last_subtitle_end, probe_video


class TimedVideoTrack:
    def __init__(
        self, path: Path, codec: str, width: int, height: int, rate: Fraction, base: Fraction
    ) -> None:
        import PyNvVideoCodec as nvc

        self.path = path
        # The MOV muxer may raise a small track timescale when writing its
        # header. Pick an exact multiple up front so packet ticks stay exact.
        scale = base.denominator
        while scale < 16384:
            scale *= 2
        self._ticks = base.numerator * (scale // base.denominator)
        self._mux: nvc.FFmpegMuxer | None = nvc.FFmpegMuxer(
            str(path),
            nvc.MEDIA_FORMAT.MP4,
            codec,
            width,
            height,
            rate.numerator,
            rate.denominator,
            1,
            scale,
        )

    def write(self, packet: NvencPacket, pts: int, duration: int) -> None:
        ticks = pts * self._ticks
        if self._mux is None or not self._mux.Mux(
            packet["data"],
            ticks,
            ticks,
            duration * self._ticks,
            0,
            int(packet["picture_type"] in (2, 3)),
            packet["timestamp"],
        ):
            raise MediaPreservationError("Cannot write timestamped NVENC packet")

    def close(self) -> None:
        if self._mux is None:
            return
        try:
            self._mux.Finalize()
        finally:
            self._mux = None  # Release the AVFormatContext even if the trailer failed.


def _movie_timescale(
    start: Fraction, end: Fraction | None, audio_timescales: tuple[int, ...]
) -> int:
    # Edit lists use one signed 32-bit movie clock for every track. Keep
    # video precision if an unusual extra clock cannot fit in the LCM.
    scale = start.denominator
    if scale >= 2**31:
        raise MediaPreservationError("Video start time exceeds the MOV movie timescale limit")
    for clock in (1000, end.denominator if end is not None else 1, *audio_timescales):
        candidate = lcm(scale, clock)
        if 0 < candidate < 2**31:
            scale = candidate
    return scale


def remux_track(
    track: Path,
    source: Path,
    output: Path,
    *,
    start: Fraction,
    end: Fraction | None,
    color_args: list[str],
    geometry: DisplayGeometry = DEFAULT_GEOMETRY,
    output_size: tuple[int, int] | None = None,
    track_properties: VideoTrackProperties = EMPTY_TRACK_PROPERTIES,
    source_container: ContainerMetadata | None = None,
) -> VideoMetadata:
    """Remux the track and return the metadata probed from the finished container."""
    # The video-only track starts at zero. Apply a common origin shift only
    # for negative video starts; never reset the audio clock independently.
    shift = max(Fraction(0), -start)
    rotation_in, geometry_out = rotation_args(geometry, output)
    expected = muxed_track_properties(track_properties, output)
    if geometry != DEFAULT_GEOMETRY and output_size is None:
        raise MediaPreservationError("Output dimensions required to preserve display geometry")
    muxer = output_muxer(output)
    if source_container is None:
        source_container = probe_video(source).container
    if geometry.sar != 1 and output_size is not None:
        dar = Fraction(*output_size) * geometry.sar
        geometry_out += ["-aspect:v:0", f"{dar.numerator}:{dar.denominator}"]
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-copyts",
        "-itsoffset",
        f"{float(start + shift):.9f}",
        *rotation_in,
        "-i",
        str(track),
        *(["-itsoffset", f"{float(shift):.9f}"] if shift else []),
        "-i",
        str(source),
        *build_ffmpeg_stream_copy_args(preserve_chapters=end is None),
        *color_args,
        *geometry_out,
        *video_track_args(expected),
        "-avoid_negative_ts",
        "disabled",
    ]
    if end is not None:
        command.extend(["-to", f"{float(end + shift):.9f}"])
    if muxer in {"mov", "mp4"}:
        scale = _movie_timescale(start, end, source_container.audio_timescales)
        command.extend(["-movflags", "+faststart", "-movie_timescale", str(scale)])
    result = subprocess.run([*command, "-f", muxer, str(output)], capture_output=True, text=True)
    if result.returncode:
        raise MediaPreservationError(f"Cannot remux timestamped video: {result.stderr.strip()}")
    observed = probe_video(output)
    verify_video_track(expected, observed.track_properties, output)
    for field in ("title", "comment"):
        value = getattr(source_container, field)
        if value is not None and getattr(observed.container, field) != value:
            raise MediaPreservationError(f"Output container did not preserve global {field}")
    if len(source_container.subtitle_clocks) != len(observed.container.subtitle_clocks):
        raise MediaPreservationError("Output container did not preserve all subtitle tracks")
    if end is not None and observed.container.subtitle_clocks:
        subtitle_end = last_subtitle_end(output, observed.container)
        if subtitle_end is not None and subtitle_end > end + shift:
            raise MediaPreservationError(
                f"Copied subtitle ends at {float(subtitle_end):.6f}s, beyond the "
                f"--max-frames boundary ({float(end + shift):.6f}s). "
                "Trim subtitles first, choose another cutoff or process the full video."
            )
    if geometry != DEFAULT_GEOMETRY and (
        (observed.width, observed.height) != output_size or observed.geometry != geometry
    ):
        raise MediaPreservationError("Output container did not preserve video display geometry")
    return observed
