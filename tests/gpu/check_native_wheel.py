"""Exercise the native GPU wheel and the processing CLI shared with production."""

import json
import subprocess
import sys
import unittest
from ctypes import addressof, c_int, c_uint64, c_void_p, sizeof, string_at
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from check_onnx_provenance import write_input, write_model
from cuda.bindings import driver, runtime

from trtvideo.video.nvcodec.hdr_kernels import HdrKernels
from trtvideo.video.nvcodec.kernel_module import KernelModule

FRAME_COUNT = 17  # Two decoder batches and one frame from the next batch.


class NativeWheelTest(unittest.TestCase):
    def test_installed_hdr_kernel(self):
        # Two pixels: sum 4 nits, peak 3 nits, in the kernel's fixed-point units.
        totals = (c_uint64 * 4)(4 * 256, 3 * 256, 0, 0)
        ok = runtime.cudaError_t.cudaSuccess
        status, ptr = runtime.cudaMalloc(sizeof(totals))
        self.assertEqual(status, ok)
        self.addCleanup(runtime.cudaFree, ptr)
        kind = runtime.cudaMemcpyKind
        self.assertEqual(
            runtime.cudaMemcpy(ptr, addressof(totals), sizeof(totals), kind.cudaMemcpyHostToDevice),
            (ok,),
        )
        kernels = HdrKernels(0, 0)
        self.addCleanup(kernels.close)
        kernels.launch("light_frame", 1, 1, c_void_p(ptr), c_int(2), block=1)
        self.assertEqual(runtime.cudaDeviceSynchronize(), (ok,))
        self.assertEqual(
            runtime.cudaMemcpy(addressof(totals), ptr, sizeof(totals), kind.cudaMemcpyDeviceToHost),
            (ok,),
        )
        self.assertEqual(list(totals), [0, 0, 3, 2])

    def test_gpu_extra_excludes_torch(self):
        self.assertIsNone(find_spec("torch"), "the gpu extra should not install PyTorch")

    def test_installed_sdr_kernel(self):
        # A zero RGB model output must encode as neutral limited-range black.
        status, ptr = runtime.cudaMalloc(48 + 6)
        self.assertEqual(status, runtime.cudaError_t.cudaSuccess)
        self.addCleanup(runtime.cudaFree, ptr)
        self.assertEqual(runtime.cudaMemset(ptr, 0, 54), (runtime.cudaError_t.cudaSuccess,))
        kernels = KernelModule(0, 0, "sdr_bt709.cu", cubin=True)
        self.addCleanup(kernels.close)
        kernels.launch(
            "sdr_output", 1, 1, c_void_p(ptr), c_void_p(ptr + 48), c_int(2), c_int(2), c_int(2)
        )
        output = bytearray(6)
        self.assertEqual(
            runtime.cudaMemcpy(output, ptr + 48, 6, runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost),
            (runtime.cudaError_t.cudaSuccess,),
        )
        self.assertEqual(list(output), [16, 16, 16, 16, 128, 128])

    def test_installed_gpu_profile(self):
        scripts = Path(sys.executable).parent
        self.assertEqual(driver.cuInit(0)[0], driver.CUresult.CUDA_SUCCESS)
        status, visible_device = driver.cuDeviceGet(0)
        self.assertEqual(status, driver.CUresult.CUDA_SUCCESS)
        status, uuid = driver.cuDeviceGetUuid(visible_device)
        self.assertEqual(status, driver.CUresult.CUDA_SUCCESS)
        with TemporaryDirectory() as directory:
            work = Path(directory)
            write_model(work / "model.onnx", dynamic=False)
            write_input(work / "input.mp4")
            subprocess.run([scripts / "trtvideo", "doctor"], check=True, cwd=work)
            subprocess.run(
                [scripts / "build-engine", "model.onnx", "--output", "model.engine"],
                check=True,
                cwd=work,
            )
            manifest = json.loads((work / "model.engine.json").read_text())
            self.assertEqual(
                manifest["gpu_uuid"], f"GPU-{UUID(bytes=string_at(uuid.getPtr(), 16))}"
            )
            self.assertGreater(manifest["cuda_version"], 0)
            self.assertRegex(manifest["gpu_compute_capability"], r"^\d+\.\d+$")
            # Each policy needs a fresh CUDA primary context. Omit the flag for the default.
            auto = self._process(work, scripts / "trtvideo", "auto")
            blocking = self._process(work, scripts / "trtvideo", "blocking")
            self.assertEqual(auto, blocking)

    def _process(self, work, cli, policy):
        output = work / f"{policy}.mp4"
        result = work / f"{policy}.json"
        lifecycle = work / f"{policy}.lifecycle.json"
        subprocess.run(
            [
                cli,
                "--engine",
                "model.engine",
                "--input",
                "input.mp4",
                "--output",
                output,
                "--max-frames",
                str(FRAME_COUNT),
                "--result-json",
                result,
                "--benchmark-lifecycle-json",
                lifecycle,
                *(["--cuda-wait", policy] if policy != "auto" else []),
            ],
            check=True,
            cwd=work,
        )
        self.assertEqual(json.loads(result.read_text())["request"]["cuda_wait"], policy)
        conversion = json.loads(lifecycle.read_text())["sdr_conversion"]
        self.assertEqual(conversion["backend"], "fused-bt709-fp32")
        data = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_streams",
                    "-show_packets",
                    "-of",
                    "json",
                    output,
                ]
            )
        )
        (stream,) = data["streams"]
        self.assertEqual(
            (stream["width"], stream["height"], stream["codec_name"]), (320, 192, "h264")
        )
        self.assertEqual(stream["pix_fmt"], "yuv420p")
        self.assertEqual(stream["color_range"], "tv")
        for key in ("color_space", "color_transfer", "color_primaries"):
            self.assertEqual(stream[key], "bt709")
        self.assertGreater(int(stream["bit_rate"]), 0)
        self.assertAlmostEqual(float(stream["duration"]), FRAME_COUNT / 24, places=5)
        pts = [int(packet["pts"]) for packet in data["packets"]]
        self.assertEqual(len(pts), FRAME_COUNT)
        self.assertEqual(pts, sorted(set(pts)))
        hashes = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-i",
                output,
                "-map",
                "0:v:0",
                "-f",
                "framehash",
                "-",
            ]
        )
        frames = [line for line in hashes.splitlines() if not line.startswith(b"#")]
        self.assertEqual(len(frames), FRAME_COUNT)
        return pts, frames


if __name__ == "__main__":
    unittest.main()
