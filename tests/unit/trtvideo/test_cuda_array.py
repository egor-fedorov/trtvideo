from __future__ import annotations

import numpy as np
import pytest

from trtvideo.video.nvcodec.surface import nv12_nhwc_view, nv12_plane_views, surface_layout


class FakeCudaBuffer:
    def __init__(self, interface):
        self.__cuda_array_interface__ = interface


class FakeTensor:
    def __init__(self, interface):
        self.buffer = FakeCudaBuffer(interface)

    def cuda(self):
        return self.buffer


def test_nv12_view_crops_pitch_padding_without_copying() -> None:
    source = FakeTensor(
        {
            "version": 3,
            "shape": (1080, 1344),
            "typestr": np.dtype(np.uint8).str,
            "data": (123456, False),
            "strides": (1344, 1),
        }
    )

    view = nv12_nhwc_view(source, height=720, width=1280)

    assert view.__cuda_array_interface__ == {
        "version": 3,
        "shape": (1, 1080, 1280, 1),
        "typestr": "|u1",
        "data": (123456, False),
        "strides": (1_451_520, 1344, 1, 1),
    }
    assert view.owner[0] is source


@pytest.mark.parametrize(
    "shape,strides",
    [
        ((100, 100), None),
        ((1081, 1344), None),
        ((1080, 1280), (1279, 1)),
        ((1080, 1280), (2560, 2)),
        ((1080, 1280), (1280,)),
    ],
)
def test_nv12_paths_reject_ambiguous_uv_offsets_and_invalid_pitch(shape, strides) -> None:
    source = FakeTensor(
        {
            "version": 3,
            "shape": shape,
            "typestr": np.dtype(np.uint8).str,
            "data": (123456, False),
            "strides": strides,
        }
    )

    with pytest.raises(ValueError, match="native"):
        nv12_nhwc_view(source, height=720, width=1280)
    with pytest.raises(ValueError, match="native"):
        surface_layout(source, 1280, 720, 1)


def test_nv12_view_accepts_single_channel_hwc_surface() -> None:
    source = FakeTensor(
        {
            "version": 3,
            "shape": (1080, 1344, 1),
            "typestr": np.dtype(np.uint8).str,
            "data": (123456, False),
            "strides": (1344, 1, 1),
        }
    )

    view = nv12_nhwc_view(source, height=720, width=1280)

    assert view.__cuda_array_interface__["shape"] == (1, 1080, 1280, 1)
    assert view.__cuda_array_interface__["strides"] == (1_451_520, 1344, 1, 1)


def test_nv12_plane_views_preserve_pitch_and_offset_uv_rows() -> None:
    source = FakeTensor(
        {
            "version": 3,
            "shape": (1, 1080, 1280, 1),
            "typestr": np.dtype(np.uint8).str,
            "data": (123456, False),
            "strides": (1_451_520, 1344, 1, 1),
        }
    )

    y, uv = nv12_plane_views(source, height=720, width=1280)

    assert y.__cuda_array_interface__ == {
        "version": 3,
        "shape": (1, 720, 1280, 1),
        "typestr": "|u1",
        "data": (123456, False),
        "strides": (1_451_520, 1344, 1, 1),
    }
    assert uv.__cuda_array_interface__ == {
        "version": 3,
        "shape": (1, 360, 1280, 1),
        "typestr": "|u1",
        "data": (123456 + 720 * 1344, False),
        "strides": (1_451_520, 1344, 1, 1),
    }
