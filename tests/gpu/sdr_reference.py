"""Independent SDR sample reference, in 8-bit code values (not a round trip)."""

import cvcuda
import numpy as np
from check_binding_strides import _copy_planes, cudart

from trtvideo.video.nvcodec.hdr_processor import surface_layout

MATRICES = {"BT601": (0.299, 0.114), "BT709": (0.2126, 0.0722), "BT2020": (0.2627, 0.0593)}


def sample_boundaries(processor, nv12, rgb, *, rowalign=1):
    """Upload independent model and decoder fixtures, then read both GPU boundaries."""
    rt = processor.runtime
    oh, ow = rt.output_h, rt.output_w
    width = nv12.shape[1]
    src = cvcuda.Tensor((1, *nv12.shape, 1), cvcuda.Type.U8, layout="NHWC", rowalign=rowalign)
    ptr, pitch = surface_layout(src, width, rt.input_h, 1)
    if rowalign > width:
        assert pitch > width
    (status,) = cudart.cudaMemcpy2D(
        ptr,
        pitch,
        nv12.ctypes.data,
        width,
        width,
        len(nv12),
        cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
    )
    assert status == cudart.cudaError_t.cudaSuccess
    _copy_planes(rt.gpu_output, rgb, upload=True)
    # These pageable host uploads use the default stream; CV-CUDA consumes them
    # on the runtime stream. Finish both uploads before submitting either consumer.
    (status,) = cudart.cudaStreamSynchronize(0)
    assert status == cudart.cudaError_t.cudaSuccess
    model_input = processor.preprocess(src)
    surface = processor.postprocess()
    rt.synchronize()
    actual_rgb = np.empty((1, 3, rt.input_h, width), rgb.dtype)
    _copy_planes(model_input, actual_rgb, upload=False)
    actual_yuv = np.empty((oh * 3 // 2, ow), np.uint8)
    ptr, pitch = surface_layout(surface, ow, oh, 1)
    (status,) = cudart.cudaMemcpy2D(
        actual_yuv.ctypes.data,
        ow,
        ptr,
        pitch,
        ow,
        len(actual_yuv),
        cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
    )
    assert status == cudart.cudaError_t.cudaSuccess

    return actual_rgb, actual_yuv


def boundary_errors(processor, *, matrix, limited, dtype):
    """Return signed, per-sample differences from the final rounded FP64 reference."""
    rt = processor.runtime
    h, w = rt.input_h, rt.input_w
    oh, ow = rt.output_h, rt.output_w
    rng = np.random.default_rng(312)
    ymin, yrange, crange = (16, 219, 224) if limited else (0, 255, 255)
    nv12 = np.empty((h * 3 // 2, w), np.uint8)
    nv12[:h] = rng.integers(ymin, ymin + yrange + 1, (h, w))
    nv12[h:] = rng.integers(16 if limited else 0, 241 if limited else 256, (h // 2, w))
    nv12[:2, :4] = [ymin, ymin + yrange, ymin, ymin + yrange]
    nv12[h, :4] = 128

    # Unrelated model output; test clipping, half-code steps and nonuniform 2x2 blocks.
    rgb = rng.uniform(-0.1, 1.1, (1, 3, oh, ow)).astype(dtype)
    rgb[:, 0, :2] = ((np.arange(ow) + 0.5) % 255) / 255
    actual_rgb, actual_yuv = sample_boundaries(processor, nv12, rgb)

    kr, kb = MATRICES[matrix]
    kg = 1 - kr - kb
    y = (nv12[:h].astype(np.float64) - ymin) / yrange
    uv = (nv12[h:].reshape(h // 2, w // 2, 2).astype(np.float64) - 128) / crange
    cb, cr = uv.repeat(2, axis=0).repeat(2, axis=1).transpose(2, 0, 1)
    r, b = y + 2 * (1 - kr) * cr, y + 2 * (1 - kb) * cb
    g = (y - kr * r - kb * b) / kg
    expected_rgb = np.rint(255 * np.clip([r, g, b], 0, 1))

    r, g, b = np.clip(rgb[0].astype(np.float64), 0, 1)
    y = kr * r + kg * g + kb * b

    def chroma(values):
        mean = values.reshape(oh // 2, 2, ow // 2, 2).mean(axis=(1, 3))
        return np.rint(np.clip(128 + crange * mean, 0, 255))

    return {
        "RGB": np.rint(actual_rgb[0].astype(np.float64) * 255) - expected_rgb,
        "Y": actual_yuv[:oh] - np.rint(ymin + yrange * y),
        "Cb": actual_yuv[oh:, ::2] - chroma((b - y) / (2 * (1 - kb))),
        "Cr": actual_yuv[oh:, 1::2] - chroma((r - y) / (2 * (1 - kr))),
    }
