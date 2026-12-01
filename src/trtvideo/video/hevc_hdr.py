"""Static HDR SEI in HEVC access units. Only compressed headers reach this module."""

import re
import struct
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryFile
from typing import IO, Any

from trtvideo.video.color import ColorContractError

_START = re.compile(b"\x00\x00(?:\x00)?\x01")
_MAX_HEADER = 8 * 1024 * 1024
MDCV, CLL = 137, 144


@dataclass(frozen=True, slots=True)
class StaticHdr:
    mastering: bytes | None = None
    light: tuple[int, int] | None = None

    def source_peak(self, *, hlg: bool) -> float:
        if hlg:
            return 1000.0
        if self.light and self.light[0]:
            return min(10000.0, float(self.light[0]))
        if self.mastering:
            return min(10000.0, struct.unpack_from(">I", self.mastering, 16)[0] / 10000)
        return 1000.0


def _headers(stream: IO[bytes]) -> Iterator[bytes]:
    pending = b""
    while chunk := stream.read(65536):
        parts = _START.split(pending + chunk)
        for part in parts[:-1]:
            if nal := part.rstrip(b"\0"):
                yield nal
        pending = parts[-1]
        if len(pending) > _MAX_HEADER:
            raise ColorContractError("Unreasonably large HEVC header")
    if nal := pending.rstrip(b"\0"):
        yield nal


def _sei(nal: bytes) -> Iterator[tuple[int, bytes]]:
    rbsp = re.sub(b"\x00\x00\x03(?=[\x00-\x03])", b"\0\0", nal[2:])
    i = 0
    while i < len(rbsp) and not (i == len(rbsp) - 1 and rbsp[i] == 0x80):
        fields = []
        for _ in range(2):
            value = 0
            while i < len(rbsp) and rbsp[i] == 255:
                i += 1
                value += 255
            if i == len(rbsp):
                raise ColorContractError("Truncated HEVC SEI header")
            fields.append(value + rbsp[i])
            i += 1
        kind, size = fields
        if i + size > len(rbsp):
            raise ColorContractError("Truncated HEVC SEI payload")
        yield kind, rbsp[i : i + size]
        i += size


def _record(records: dict[int, bytes], kind: int, payload: bytes) -> None:
    if len(payload) != (24 if kind == MDCV else 4):
        raise ColorContractError("Invalid static HDR metadata length")
    if kind == MDCV:
        *coords, high, low = struct.unpack(">8H2I", payload)
        if max(coords) > 50000 or high <= low or high > 100_000_000:
            raise ColorContractError("Invalid mastering-display metadata")
    if records.setdefault(kind, payload) != payload:
        raise ColorContractError("Conflicting or changing static HDR metadata")


def _container_metadata(records: dict[int, bytes], side: tuple[dict[str, Any], ...]) -> None:
    for item in side:
        name = item.get("side_data_type")
        try:
            if name == "Mastering display metadata":
                coords = [
                    Fraction(item[f"{p}_{c}"]) * 50000
                    for p in ("green", "blue", "red", "white_point")
                    for c in ("x", "y")
                ]
                luma = [Fraction(item[f"{v}_luminance"]) * 10000 for v in ("max", "min")]
                values = coords + luma
                if any(v.denominator != 1 for v in values):
                    raise ValueError("not representable in mastering-display units")
                _record(records, MDCV, struct.pack(">8H2I", *(int(v) for v in values)))
            elif name == "Content light level metadata":
                _record(
                    records,
                    CLL,
                    struct.pack(">HH", int(item["max_content"]), int(item["max_average"])),
                )
        except (ValueError, KeyError, ArithmeticError, struct.error) as exc:
            raise ColorContractError(f"Invalid container {name}: {exc}") from exc


def inspect_hdr(path: Path, side: tuple[dict[str, Any], ...] = ()) -> StaticHdr:
    records: dict[int, bytes] = {}
    _container_metadata(records, side)
    # NVENC can omit container field_order. Check the actual SPS instead of guessing.
    trace = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "info",
            "-i",
            str(path),
            "-map",
            "0:V:0",
            "-c:v",
            "copy",
            "-bsf:v",
            "hevc_mp4toannexb,filter_units=pass_types=33,trace_headers",
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if (
        trace.returncode
        or b"pic_width_in_luma_samples" not in trace.stderr
        or re.search(
            rb"(?:field_seq_flag|general_interlaced_source_flag)\s+[01]+\s+=\s+1\b", trace.stderr
        )
    ):
        raise ColorContractError("Cannot establish a progressive HEVC picture sequence")
    transfer_codes = {
        int(value)
        for value in re.findall(rb"\btransfer_characteristics\s+[01]+\s+=\s+(\d+)", trace.stderr)
    }
    sps = None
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
        "hevc_mp4toannexb,filter_units=pass_types=33|39|40|62|63",
        "-f",
        "hevc",
        "pipe:1",
    ]
    with (
        TemporaryFile() as errors,
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors) as p,
    ):
        assert p.stdout is not None
        try:
            for nal in _headers(p.stdout):
                kind = (nal[0] >> 1) & 63
                if kind == 33:
                    if sps is not None and nal != sps:
                        raise ColorContractError(
                            "Changing HEVC sequence parameters are unsupported for HDR"
                        )
                    sps = nal
                elif kind in (62, 63):
                    raise ColorContractError(
                        "Dolby Vision or nonstandard HEVC metadata is unsupported"
                    )
                elif kind in (39, 40):
                    for payload_type, data in _sei(nal):
                        if payload_type in (MDCV, CLL):
                            _record(records, payload_type, data)
                        elif payload_type == 4 and data.startswith(b"\xb5\x00\x3c\x00\x01\x04"):
                            raise ColorContractError("Dynamic HDR10+ metadata is unsupported")
                        elif payload_type == 147 and (
                            len(data) != 1 or transfer_codes != {data[0]}
                        ):
                            raise ColorContractError(
                                "Alternative transfer characteristics conflict with the HEVC SPS"
                            )
        finally:
            p.stdout.close()
        if p.wait() or not sps:
            errors.seek(0)
            raise ColorContractError(
                f"Cannot inspect HEVC headers: {errors.read(2048).decode(errors='replace')}"
            )
    return StaticHdr(
        records.get(MDCV), struct.unpack(">HH", records[CLL]) if CLL in records else None
    )


def with_static_sei(packet: bytes, metadata: StaticHdr) -> bytes:
    """Insert one prefix SEI before the first VCL in a fresh NVENC random-access unit."""
    body = bytearray()
    for kind, payload in (
        (MDCV, metadata.mastering),
        (CLL, struct.pack(">HH", *metadata.light) if metadata.light is not None else None),
    ):
        if payload is not None:
            body.extend((kind, len(payload)))
            body.extend(payload)
    if not body:
        return packet
    body.append(0x80)
    escaped = bytearray()
    zeroes = 0
    for byte in body:
        if zeroes == 2 and byte <= 3:
            escaped.append(3)
            zeroes = 0
        escaped.append(byte)
        zeroes = zeroes + 1 if byte == 0 else 0
    for start in _START.finditer(packet):
        if start.end() < len(packet) and ((packet[start.end()] >> 1) & 63) < 32:
            i = start.start()
            return packet[:i] + b"\x00\x00\x00\x01\x4e\x01" + escaped + packet[i:]
    raise ColorContractError("Missing VCL NAL in HDR random-access packet")
