"""Check compressed H.264/HEVC sequence headers before starting threaded NVDEC."""

import re
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from tempfile import TemporaryFile
from typing import IO

from trtvideo.video.color import ColorContractError

START_CODE = re.compile(b"\x00\x00(?:\x00)?\x01")
_MAX_HEADER = 8 * 1024 * 1024


def _headers(stream: IO[bytes]) -> Iterator[bytes]:
    pending = b""
    while chunk := stream.read(65536):
        parts = START_CODE.split(pending + chunk)
        for part in parts[:-1]:
            if nal := part.rstrip(b"\0"):
                yield nal
        pending = parts[-1]
        if len(pending) > _MAX_HEADER:
            raise ColorContractError("Unreasonably large video header")
    if nal := pending.rstrip(b"\0"):
        yield nal


def check_sequence(
    path: Path,
    codec: str | None,
    *,
    hdr_metadata: Callable[[int, bytes], None] | None = None,
) -> None:
    # A size increase can abort the native decoder thread before Python sees
    # a frame. A decrease may still report the original surface dimensions.
    if codec not in {"h264", "hevc"}:
        return
    sps_type = 7 if codec == "h264" else 33
    units = str(sps_type) + ("|39|40|62|63" if hdr_metadata else "")
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:V:0",
        "-c:v",
        "copy",
        "-bsf:v",
        f"{codec}_mp4toannexb,filter_units=pass_types={units}",
        "-f",
        codec,
        "pipe:1",
    ]
    sps = None
    with (
        TemporaryFile() as errors,
        # SPS units can be minutes apart. Do not buffer until a 64 KiB read fills.
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, bufsize=0) as process,
    ):
        assert process.stdout is not None
        try:
            for nal in _headers(process.stdout):
                kind = nal[0] & 31 if codec == "h264" else (nal[0] >> 1) & 63
                if kind == sps_type:
                    if sps is not None and nal != sps:
                        raise ColorContractError(
                            f"Changing {codec.upper()} sequence parameters are unsupported. "
                            "Split the input into constant-format clips first."
                        )
                    sps = nal
                elif hdr_metadata is not None:
                    hdr_metadata(kind, nal)
            returncode = process.wait()
        except BaseException:
            # Closing the pipe alone only stops FFmpeg at its next write. This
            # scan has no output file to finalize; Popen reaps the child on exit.
            process.kill()
            raise
        if returncode or not sps:
            errors.seek(0)
            detail = errors.read(2048).decode(errors="replace").strip() or "missing SPS"
            raise ColorContractError(f"Cannot inspect {codec.upper()} headers: {detail}")
