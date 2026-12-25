"""GPU-resident video processing via PyNvVideoCodec, CV-CUDA, and TensorRT."""

from __future__ import annotations

import sys
import time
from collections.abc import Generator, Iterator
from contextlib import closing, contextmanager, nullcontext
from fractions import Fraction
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, TextIO

from trtvideo.benchmarking.lifecycle import LifecycleRecorder
from trtvideo.diagnostics.nvtx import NvtxAnnotator
from trtvideo.diagnostics.profiling import ProfileCollector, write_profile_report
from trtvideo.diagnostics.timing import FrameTimings
from trtvideo.models.color_domain import require_model_domain
from trtvideo.pipelines.config import PipelineError, ProcessConfig
from trtvideo.pipelines.reporting import (
    JsonLinesWriter,
    ProcessReportingError,
    build_progress_event,
    print_process_summary,
    render_progress,
    summarize_process_timing,
    write_process_result,
)
from trtvideo.runtime.cleanup import release_after
from trtvideo.runtime.cuda_wait import enable_blocking_wait
from trtvideo.runtime.errors import EngineError
from trtvideo.video.color import ColorContractError, ColorTags, SdrColorContract
from trtvideo.video.hdr import HLG, HdrContract, hdr_contract
from trtvideo.video.hevc_hdr import StaticHdr, inspect_hdr
from trtvideo.video.metadata import VideoMetadata
from trtvideo.video.nvcodec.bitrate import MAX_NVENC_BITRATE_BPS, auto_bitrate_from_source
from trtvideo.video.nvcodec.decoder import iter_locked_decode_frames, iter_sequential_frames
from trtvideo.video.nvcodec.encoder import (
    NvencCbrContract,
    format_nvenc_fps,
    gop_size_for_one_second,
)
from trtvideo.video.nvcodec.frame_processor import NvcodecFrameProcessor
from trtvideo.video.nvcodec.hdr_processor import HdrFrameProcessor
from trtvideo.video.nvcodec.sdr_processor import (
    FusedSdrFrameProcessor,
    create_sdr_processor,
    sdr_conversion,
)
from trtvideo.video.output import (
    AtomicOutputTransaction,
    MediaPreservationError,
)
from trtvideo.video.output.hdr_track import signal_static_hdr, write_hdr_packet
from trtvideo.video.output.preservation import rotation_args
from trtvideo.video.output.timed_track import TimedVideoTrack, remux_track
from trtvideo.video.output.timeline import PacketTimeline
from trtvideo.video.probe import (
    SkippedVideoStart,
    VideoProbeError,
    last_frame_end,
    probe_video,
    validate_decoded_start,
    validate_video_clock,
)
from trtvideo.video.sequence import check_sequence

if TYPE_CHECKING:
    import cvcuda
    from PyNvVideoCodec import DecodedFrame, PyNvEncoder, ThreadedDecoder

    from trtvideo.runtime.cvcuda_tensorrt import CvcudaTensorRTRuntime


@contextmanager
def _codec_errors(stage: str) -> Generator[None, None, None]:
    import PyNvVideoCodec as nvc

    try:
        yield
    except (nvc.PyNvVCException, nvc.PyNvVCExceptionUnsupported) as exc:
        detail = " ".join(str(exc).partition("\nat /")[0].split()) or type(exc).__name__
        raise PipelineError(f"{stage} failed: {detail}") from exc


class NvcodecPipeline:
    """Orchestrate NVDEC -> CV-CUDA -> TensorRT -> CV-CUDA -> NVENC."""

    _DECODE_BATCH_SIZE = 8

    def __init__(self, config: ProcessConfig, *, stdout: TextIO | None = None) -> None:
        self.config = config
        self._stdout = stdout
        hdr = config.hdr_mode == "preserve"
        tone = config.hdr_mode == "tonemap"
        self._input_stage = "p010_tonemap" if tone else ("p010_to_rgb" if hdr else "nv12_to_rgb")
        self._output_stage = "rgb_to_p010" if hdr else "rgb_to_nv12"
        self._stage_keys = {
            (
                "P010 to SDR RGB" if tone else ("P010 to RGB" if hdr else "NV12→RGB")
            ): self._input_stage,
            "TRT inference": "trt",
            ("RGB to P010" if hdr else ("RGB to NV12" if tone else "RGB→NV12")): self._output_stage,
            "NVENC encode": "encode",
        }
        self._info: VideoMetadata | None = None
        self._color: ColorTags | None = None
        self._hdr: HdrContract | None = None
        self._static_hdr = StaticHdr()
        self._runtime_engine: CvcudaTensorRTRuntime | None = None
        self._decoder: ThreadedDecoder | None = None
        self._encoder: PyNvEncoder | None = None
        self._track: TimedVideoTrack | None = None
        self._timeline: PacketTimeline | None = None
        self._slot = 0
        self._frame_processor: (
            NvcodecFrameProcessor | FusedSdrFrameProcessor | HdrFrameProcessor | None
        ) = None
        self._profiler: ProfileCollector | None = None
        self._working_output_path: Path | None = None
        self._total_frames: int | None = None
        self._progress_writer: JsonLinesWriter | None = None
        self._nvtx = NvtxAnnotator.from_environment()
        self._lifecycle = LifecycleRecorder(config.benchmark_lifecycle_path)
        self._lifecycle.mark_phase("pipeline_created")

    def run(self) -> None:
        """Process the configured video and atomically publish its output."""
        try:
            self._run()
        except (
            ColorContractError,
            MediaPreservationError,
            OSError,
            ProcessReportingError,
            EngineError,
            VideoProbeError,
        ) as exc:
            raise PipelineError(str(exc)) from exc
        finally:
            self._progress_writer = None
            # Reports need the runtime; callers retaining the pipeline afterwards do not.
            self._decoder = None
            self._encoder = None
            self._profiler = None  # Holds runtime.synchronize.
            self._runtime_engine = None

    def _run(self) -> None:
        pipeline_started = time.perf_counter()
        self._validate_paths()
        info = probe_video(str(self.config.input_path))
        self._info = info
        self._lifecycle.mark_phase("video_probed")
        self._log_input(info)
        self._hdr = hdr_contract(
            info, self.config.hdr_mode, self.config.codec, self.config.output_path
        )
        self._color = self._hdr.output if self._hdr else SdrColorContract.from_video_info(info)
        self._validate_video_input(info)
        try:
            engine_digest = require_model_domain(
                self.config.engine_path,
                self._hdr.domain if self._hdr else "sdr",
                self.config.engine_manifest_path,
            )
        except (OSError, ValueError) as exc:
            raise PipelineError(str(exc)) from exc
        # HDR capability queries can initialize CUDA before the TensorRT runtime.
        if self.config.cuda_wait == "blocking":
            enable_blocking_wait(self.config.gpu_id)
        if self._hdr:
            from trtvideo.video.nvcodec.capabilities import require_encoder, require_main10_decoder

            with _codec_errors("HDR codec capability query"):
                require_main10_decoder(self.config.gpu_id, (info.width, info.height))
                require_encoder(
                    self.config.gpu_id, self.config.codec, ten_bit=self._hdr.mode == "preserve"
                )
            self._static_hdr = inspect_hdr(self.config.input_path, info.stream_side_data)
        else:
            check_sequence(self.config.input_path, info.codec_name)
        self._total_frames = self.config.max_frames if self.config.max_frames > 0 else None
        if self._total_frames is not None and info.nb_frames > 0:
            self._total_frames = min(self._total_frames, info.nb_frames)
        if self._total_frames is None and info.nb_frames > 0:
            self._total_frames = info.nb_frames

        frame_times = FrameTimings(self.config.warmup_frames)
        transaction = AtomicOutputTransaction(
            str(self.config.input_path),
            str(self.config.output_path),
            preserve_chapters=self.config.max_frames <= 0,
            track_properties=info.track_properties,
            mp4_copy_candidate=info.mp4_copy_candidate,
            codec=self.config.codec,
            main10=self._hdr is not None and self._hdr.mode == "preserve",
        )
        try:
            with (
                transaction as working_output_path,
                TemporaryDirectory(dir=working_output_path.parent, prefix=".trtvideo-") as tmp,
                JsonLinesWriter(self.config.progress_jsonl_path, stdout=self._stdout) as writer,
            ):
                self._progress_writer = writer
                self._working_output_path = working_output_path
                self._track_path = Path(tmp) / "video.mp4"
                self._lifecycle.mark_phase("preservation_preflight_completed")
                with release_after(self._cleanup):
                    frame_loop_sec, active_pipeline_sec = self._execute_pipeline(
                        frame_times, engine_digest
                    )
            self._lifecycle.mark_phase("output_committed")
        finally:
            self._working_output_path = None

        pipeline_wall_sec = time.perf_counter() - pipeline_started
        self._lifecycle.mark_phase("reporting_started")
        self._lifecycle.write(frame_times.all_frames.count)
        self._report_profile(frame_times, active_pipeline_sec)
        summary = summarize_process_timing(
            frame_times,
            frame_loop_sec=frame_loop_sec,
            active_pipeline_sec=active_pipeline_sec,
            pipeline_wall_sec=pipeline_wall_sec,
        )
        print_process_summary(self.config, summary)
        if self.config.result_json_path is not None:
            runtime = self._runtime()
            write_process_result(
                self.config,
                summary,
                info=info,
                gpu_name=runtime.gpu_name,
                output_width=runtime.output_w,
                output_height=runtime.output_h,
                stdout=self._stdout,
            )

    def _execute_pipeline(
        self, frame_times: FrameTimings, engine_digest: str | None
    ) -> tuple[float, float]:
        from trtvideo.runtime.cvcuda_tensorrt import CvcudaTensorRTRuntime

        info = self._video_info()
        with self._nvtx.range("trtvideo.initialization"):
            self._log("\nInitializing TensorRT...")
            self._runtime_engine = CvcudaTensorRTRuntime(
                str(self.config.engine_path),
                expected_sha256=engine_digest,
                quiet=self.config.quiet,
                gpu_id=self.config.gpu_id,
                log_stream=sys.stderr,
            )
            runtime = self._runtime()
            if info.width != runtime.input_w or info.height != runtime.input_h:
                raise PipelineError(
                    f"Video {info.width}x{info.height} does not match engine "
                    f"{runtime.input_w}x{runtime.input_h}"
                )
            self._lifecycle.mark_phase("runtime_initialized")

            if self.config.profile or self.config.profile_json_path:
                self._profiler = ProfileCollector(
                    list(self._stage_keys),
                    gpu_stages=list(self._stage_keys),
                    synchronize=runtime.synchronize,
                    skip_warmup=self.config.warmup_frames,
                )

            bitrate = self._resolve_bitrate(runtime)
            with _codec_errors("NVDEC initialization"):
                self._setup_decoder()
            self._lifecycle.mark_phase("decoder_initialized")
            with _codec_errors(f"NVENC initialization ({runtime.output_w}x{runtime.output_h})"):
                self._setup_encoder(bitrate)
            self._lifecycle.mark_phase("encoder_initialized")

            if self._total_frames is None:
                self._log("\nProcessing: all available frames")
            else:
                self._log(f"\nProcessing: {self._total_frames} frames")
            self._log(
                f"Output: {self.config.output_path} ({runtime.output_w}x{runtime.output_h})\n"
            )

        wall_start = time.perf_counter()
        frames = self._decode_frames()
        with (
            _codec_errors("NVDEC/NVENC frame processing"),
            self._nvtx.range("trtvideo.frame_loop"),
            self._profiler.capture(runtime.create_timing_event)
            if self._profiler
            else nullcontext(),
            release_after(frames.close),
        ):
            self._run_frame_loop(frames, frame_times, frame_loop_started=wall_start)
        frame_loop_sec = time.perf_counter() - wall_start
        self._lifecycle.mark_phase("frame_loop_completed")
        with _codec_errors("Video finalization"), self._nvtx.range("trtvideo.finalize"):
            self._finalize()
        self._lifecycle.mark_phase("pipeline_finalized")
        return frame_loop_sec, time.perf_counter() - wall_start

    def _validate_paths(self) -> None:
        if not self.config.engine_path.is_file():
            raise PipelineError(f"Engine not found: {self.config.engine_path}")
        if not self.config.input_path.is_file():
            raise PipelineError(f"Video not found: {self.config.input_path}")
        self.config.validate_outputs()

    def _validate_video_input(self, info: VideoMetadata) -> None:
        if not self._hdr and info.field_order in {"tt", "tb", "bb", "bt"}:
            raise PipelineError(
                f"Interlaced SDR input (field_order={info.field_order}) is not supported. "
                "Deinterlace to progressive video before processing."
            )
        if not self._hdr and info.pix_fmt not in {"nv12", "yuv420p", "yuvj420p"}:
            raise PipelineError(
                "trtvideo currently supports only 8-bit SDR NV12/yuv420p/yuvj420p input, "
                f"got pix_fmt={info.pix_fmt or 'unknown'}. "
                "Transcode or tonemap the input to SDR yuv420p first."
            )
        validate_video_clock(self.config.input_path, info)
        rotation_args(info.geometry, self.config.output_path)

    def _log_input(self, info: VideoMetadata) -> None:
        self._log(
            f"Input video: {info.width}x{info.height}, {info.fps:.2f} fps, {info.nb_frames} frames"
        )
        self._log(
            "Input color: "
            f"pix_fmt={info.pix_fmt or 'unknown'}, "
            f"range={info.color_range or 'unknown'}, "
            f"space={info.color_space or 'unknown'}, "
            f"transfer={info.color_transfer or 'unknown'}, "
            f"primaries={info.color_primaries or 'unknown'}"
        )

    def _setup_decoder(self) -> None:
        self._log("Initializing NVDEC...")
        import PyNvVideoCodec as nvc

        if self._hdr:
            self._log_verbose(
                f"Native P010 input: {self._hdr.source.color_transfer}, {self._hdr.chroma} chroma"
            )
        else:
            self._log_verbose(f"CV-CUDA color spec: {self._color_contract().cvcuda_spec_name}")
        self._decoder = nvc.ThreadedDecoder(
            enc_file_path=str(self.config.input_path),
            buffer_size=self._DECODE_BATCH_SIZE,
            gpu_id=self.config.gpu_id,
            cuda_context=0,
            cuda_stream=0,
            use_device_memory=True,
            output_color_type=nvc.OutputColorType.NATIVE,
        )

    def _setup_encoder(self, bitrate: int) -> None:
        import PyNvVideoCodec as nvc

        runtime = self._runtime()
        info = self._video_info()
        color = self._color_contract()
        if self._hdr:
            peak = self._static_hdr.source_peak(hlg=self._hdr.source.color_transfer == HLG)
            self._frame_processor = HdrFrameProcessor(
                runtime, self._hdr, self.config.gpu_id, source_peak=peak
            )
            if self._hdr.mode == "tonemap":
                self._log(f"HDR tonemap: {peak:g}-nit source to BT.709 100 nits before inference")
        else:
            self._frame_processor = create_sdr_processor(
                runtime,
                gpu=self.config.gpu_id,
                color_spec_name=color.cvcuda_spec_name,
                limited_range=color.limited_range,
                wait_before_input=self.config.cuda_wait == "blocking",
            )
            if self._lifecycle.enabled:
                self._lifecycle.sdr_conversion = sdr_conversion(self._frame_processor)
            self._log(f"SDR color conversion: {self._frame_processor.backend}")
        try:
            encoder_fps = format_nvenc_fps(info.fps_str)
            gop_size = gop_size_for_one_second(info.fps_str)
        except ValueError as exc:
            raise PipelineError(f"Unsupported input FPS for NVENC: {exc}") from exc

        self._log(
            f"Initializing NVENC ({self.config.codec}, {bitrate / 1e6:.1f} Mbps, "
            f"{color.cvcuda_spec_name}, fps={encoder_fps}, gop={gop_size}, bframes=0)..."
        )
        encoder_contract = NvencCbrContract(
            bitrate_bps=bitrate,
            gop_frames=gop_size,
            codec=self.config.codec,
        )
        self._encoder = nvc.CreateEncoder(
            runtime.output_w,
            runtime.output_h,
            "P010" if self._hdr and self._hdr.mode == "preserve" else "NV12",
            False,
            gpu_id=self.config.gpu_id,
            cudastream=runtime.stream_handle,
            fps=encoder_fps,
            **({"profile": "main10"} if self._hdr and self._hdr.mode == "preserve" else {}),
            **encoder_contract.pynvcodec_options(),
        )
        assert info.time_base is not None
        self._track = TimedVideoTrack(
            self._track_path,
            self.config.codec,
            runtime.output_w,
            runtime.output_h,
            Fraction(info.fps_str),
            info.time_base,
        )
        write = self._track.write
        if (
            self._hdr
            and self._hdr.mode == "preserve"
            and self._static_hdr.mastering is not None
            and self._static_hdr.light is None
        ):
            # Mastering is already known; only content light needs the finished encoded track.
            write = partial(write_hdr_packet, self._track, self._static_hdr)
        self._timeline = PacketTimeline(write)

    def _resolve_bitrate(self, runtime: CvcudaTensorRTRuntime) -> int:
        info = self._video_info()
        if self.config.bitrate_mbps is not None:
            bitrate = int(self.config.bitrate_mbps * 1_000_000)
            self._log(f"NVENC bitrate: manual {bitrate / 1e6:.1f} Mbps")
            return bitrate

        source_bitrate = info.video_bit_rate or info.container_bit_rate
        if source_bitrate:
            bitrate, pixel_ratio, fps_ratio = auto_bitrate_from_source(
                source_bitrate=source_bitrate,
                input_w=runtime.input_w,
                input_h=runtime.input_h,
                output_w=runtime.output_w,
                output_h=runtime.output_h,
                input_fps=info.fps,
                output_fps=info.fps,
            )
            source = "video stream" if info.video_bit_rate else "container"
            if not 1 <= bitrate <= MAX_NVENC_BITRATE_BPS:
                raise PipelineError(
                    f"Automatic NVENC bitrate from {source} ({bitrate} bps) is outside "
                    f"1..{MAX_NVENC_BITRATE_BPS} bps for the two-second VBV buffer. "
                    "Pass --bitrate-mbps explicitly."
                )
            self._log(
                "NVENC bitrate auto: "
                f"source={source_bitrate / 1e6:.1f} Mbps ({source}), "
                f"pixel_ratio={pixel_ratio:.2f}, fps_ratio={fps_ratio:.2f}, "
                f"target={bitrate / 1e6:.1f} Mbps"
            )
            return bitrate

        raise PipelineError(
            "nvcodec auto bitrate requires source video bitrate metadata. "
            "Pass --bitrate-mbps explicitly."
        )

    def _decode_frames(self) -> Generator[DecodedFrame, None, None]:
        try:
            yield from self._validated_frames(self._threaded_frames())
            return
        except SkippedVideoStart:
            info = self._video_info()
            if not (info.is_matroska and info.codec_name == "h264"):
                raise

        self._release_decoder()
        self._log_verbose("NVDEC skipped the first Matroska GOP; retrying from packet zero")
        runtime = self._runtime()
        yield from self._validated_frames(
            iter_sequential_frames(
                self.config.input_path,
                gpu_id=self.config.gpu_id,
                stream=runtime.stream_handle,
                synchronize=runtime.synchronize,
            )
        )

    def _validated_frames(
        self, frames: Generator[DecodedFrame, None, None]
    ) -> Generator[DecodedFrame, None, None]:
        with closing(frames):
            first = next(frames, None)
            if first is None:
                return
            validate_decoded_start(self.config.input_path, self._video_info(), first.getPTS())
            yield first
            del first
            yield from frames

    def _threaded_frames(self) -> Generator[DecodedFrame, None, None]:
        """Yield native surfaces while respecting ThreadedDecoder ownership."""
        runtime = self._runtime()
        decoder = self._decoder_instance()
        fetch_batch = decoder.get_batch_frames
        if self._nvtx.enabled:

            def annotated_fetch_batch(batch_size: int) -> list[DecodedFrame]:
                with self._nvtx.range("trtvideo.nvcodec.decode_batch"):
                    return decoder.get_batch_frames(batch_size)

            fetch_batch = annotated_fetch_batch

        yield from iter_locked_decode_frames(
            fetch_batch,
            batch_size=self._DECODE_BATCH_SIZE,
            release_batch=runtime.synchronize,
        )

    def _run_frame_loop(
        self,
        frames: Iterator[DecodedFrame],
        frame_times: FrameTimings,
        *,
        frame_loop_started: float,
    ) -> None:
        frame_index = 0
        frame_time = 0.0
        last_reported_frame = 0
        last_reported_at = frame_loop_started
        progress_enabled = not self.config.quiet or (
            self._progress_writer is not None and self._progress_writer.enabled
        )
        timeline = self._packet_timeline()
        for raw_frame in frames:
            pts = raw_frame.getPTS()
            if 0 < self.config.max_frames <= frame_index:
                timeline.set_end(pts)
                break
            self._slot = timeline.submit(pts)
            started = time.perf_counter()
            self._process_frame(raw_frame)
            completed = time.perf_counter()
            self._lifecycle.mark_frame_completed()

            frame_time = completed - started
            frame_times.record(frame_time)
            frame_index = frame_times.all_frames.count
            if progress_enabled and (
                frame_index % self.config.log_interval == 0
                or frame_index == 1
                or frame_index == self._total_frames
            ):
                reported_at = time.perf_counter()
                self._report_progress(
                    frame_index=frame_index,
                    frame_loop_elapsed_sec=reported_at - frame_loop_started,
                    last_frame_processing_sec=frame_time,
                    window_frames=frame_index - last_reported_frame,
                    window_elapsed_sec=reported_at - last_reported_at,
                )
                last_reported_frame = frame_index
                last_reported_at = reported_at
        else:
            if timeline.last is None:
                raise MediaPreservationError("No timestamped video frames decoded")
            timeline.set_end(
                last_frame_end(
                    self.config.input_path,
                    self._video_info(),
                    timeline.last,
                    decoded_frames=frame_index,
                )
            )
        if progress_enabled and frame_index > 0 and last_reported_frame != frame_index:
            reported_at = time.perf_counter()
            self._report_progress(
                frame_index=frame_index,
                frame_loop_elapsed_sec=reported_at - frame_loop_started,
                last_frame_processing_sec=frame_time,
                window_frames=frame_index - last_reported_frame,
                window_elapsed_sec=reported_at - last_reported_at,
            )

    def _report_progress(
        self,
        *,
        frame_index: int,
        frame_loop_elapsed_sec: float,
        last_frame_processing_sec: float,
        window_frames: int,
        window_elapsed_sec: float,
    ) -> None:
        event = build_progress_event(
            processed_frames=frame_index,
            total_frames=self._total_frames,
            frame_loop_elapsed_sec=frame_loop_elapsed_sec,
            last_frame_processing_sec=last_frame_processing_sec,
            window_frames=window_frames,
            window_elapsed_sec=window_elapsed_sec,
        )
        if self._progress_writer is not None:
            self._progress_writer.write(event)
        if not self.config.quiet:
            self._log(render_progress(event))

    def _process_frame(self, raw_frame: DecodedFrame) -> None:
        if self._profiler is not None:
            self._process_frame_profiled(raw_frame)
            return
        if self._nvtx.enabled:
            self._process_frame_nvtx(raw_frame)
            return

        processor = self._processor()
        nv12_input = processor.wrap_surface(raw_frame)
        processor.preprocess(nv12_input)
        processor.infer()
        nv12_output = processor.postprocess()
        self._encode_frame(nv12_output)

    def _process_frame_nvtx(self, raw_frame: DecodedFrame) -> None:
        processor = self._processor()
        nv12_input = processor.wrap_surface(raw_frame)
        with self._nvtx.range(f"trtvideo.nvcodec.{self._input_stage}"):
            processor.preprocess(nv12_input)
        with self._nvtx.range("trtvideo.nvcodec.tensorrt"):
            processor.infer()
        with self._nvtx.range(f"trtvideo.nvcodec.{self._output_stage}"):
            nv12_output = processor.postprocess()
        with self._nvtx.range("trtvideo.nvcodec.nvenc_encode"):
            self._encode_frame(nv12_output)

    def _process_frame_profiled(self, raw_frame: DecodedFrame) -> None:
        runtime = self._runtime()
        processor = self._processor()
        profiler = self._profile_collector()
        e0, e1, e2, e3, e4 = profiler.events
        nv12_input = processor.wrap_surface(raw_frame)

        e0.record(runtime.stream)
        processor.preprocess(nv12_input)
        e1.record(runtime.stream)
        processor.infer()
        e2.record(runtime.stream)
        nv12_output = processor.postprocess()
        e3.record(runtime.stream)
        self._encode_frame(nv12_output)
        e4.record(runtime.stream)

        profiler.commit()

    def _finalize(self) -> None:
        timeline = self._packet_timeline()
        with self._nvtx.range("trtvideo.nvcodec.nvenc_flush"):
            timeline.receive(self._encoder_instance().EndEncode())
            timeline.check_complete()
        self._lifecycle.mark_phase("encoder_drained")
        self._release_codecs()
        assert self._track is not None
        self._close_track()
        self._lifecycle.mark_phase("mux_input_closed")

        self._log("\nFinalizing output container...")
        with self._nvtx.range("trtvideo.nvcodec.mux_finalize"):
            base = self._video_info().time_base
            assert base is not None and timeline.first is not None and timeline.end is not None
            track = self._track_path
            # Both SDR processors average chroma over a 2x2 block. HDR uses
            # a different, position-aware resampler, including for tonemapping.
            chroma = "center"
            expected: StaticHdr | None = None
            if self._hdr and self._hdr.mode == "preserve":
                chroma = self._hdr.chroma
                expected = self._static_hdr
                if expected.light is not None:
                    processor = self._processor()
                    assert isinstance(processor, HdrFrameProcessor)
                    light = processor.measure_light(track, timeline.written)
                    expected = StaticHdr(expected.mastering, light)
                    track = signal_static_hdr(
                        track,
                        track.with_name("signalled.mp4"),
                        expected,
                        self._runtime().output_w,
                        self._runtime().output_h,
                        Fraction(self._video_info().fps_str),
                        timeline.written,
                    )
            elif self._hdr:
                chroma = "left"
            observed = remux_track(
                track,
                self.config.input_path,
                self._working_output(),
                start=timeline.first * base,
                end=timeline.end * base if self.config.max_frames else None,
                color_args=self._color_contract().remux_args(
                    self.config.codec, sar=self._video_info().geometry.sar, chroma=chroma
                ),
                geometry=self._video_info().geometry,
                track_properties=self._video_info().track_properties,
                source_container=self._video_info().container,
                output_size=(self._runtime().output_w, self._runtime().output_h),
            )
            if observed.chroma_location != chroma:
                raise PipelineError(
                    f"Final mux reported chroma_location={observed.chroma_location!r}, "
                    f"expected {chroma!r}"
                )
            if expected is not None:
                contract = hdr_contract(
                    observed, "preserve", self.config.codec, self._working_output()
                )
                if (
                    contract != self._hdr
                    or inspect_hdr(self._working_output(), observed.stream_side_data) != expected
                ):
                    raise PipelineError(
                        "Final mux did not preserve Main10 color or static HDR metadata"
                    )
            else:
                self._color_contract().verify_sdr_output(observed, self.config.codec)
                if self._hdr and any(
                    item.get("side_data_type")
                    in {"Content light level metadata", "Mastering display metadata"}
                    for item in observed.stream_side_data
                ):
                    raise PipelineError("Final mux retained HDR metadata after tonemapping")
        self._lifecycle.mark_phase("mux_completed")

    def _close_track(self) -> None:
        track, self._track = self._track, None
        if track is not None:
            track.close()

    def _release_codecs(self) -> None:
        self._encoder = None
        self._release_decoder()

    def _release_decoder(self) -> None:
        decoder, self._decoder = self._decoder, None
        if decoder is not None:
            decoder.end()

    def _cleanup(self) -> None:
        self._timeline = None
        processor, self._frame_processor = self._frame_processor, None
        with (
            release_after(processor.close) if processor is not None else nullcontext(),
            release_after(self._release_codecs),
        ):
            self._close_track()
        self._lifecycle.mark_phase("cleanup_completed")

    def _report_profile(self, frame_times: FrameTimings, wall_total: float) -> None:
        profiler = self._profiler
        if profiler is None:
            return
        runtime = self._runtime()
        info = self._video_info()
        if self.config.profile and profiler.committed_count > 0:
            profiler.print_table(
                runtime.input_w,
                runtime.input_h,
                runtime.output_w,
                runtime.output_h,
                frame_times,
                output=sys.stderr,
            )
        if self.config.profile_json_path is not None:
            write_profile_report(
                self.config.profile_json_path,
                collector=profiler,
                gpu_name=runtime.gpu_name,
                output_size=(runtime.output_w, runtime.output_h),
                video_info=info,
                engine_path=self.config.engine_path,
                input_path=self.config.input_path,
                media_output_path=self.config.output_path,
                frame_times=frame_times,
                wall_total_sec=wall_total,
                stage_key_map=self._stage_keys,
            )

    def _encode_frame(self, nv12_output: cvcuda.Tensor) -> None:
        from PyNvVideoCodec import NV_ENC_PIC_PARAMS

        params = NV_ENC_PIC_PARAMS()
        params.inputTimeStamp = self._slot
        packets = self._encoder_instance().Encode(nv12_output, params)
        self._packet_timeline().receive(packets)

    def _video_info(self) -> VideoMetadata:
        if self._info is None:
            raise RuntimeError("Video metadata is not initialized")
        return self._info

    def _color_contract(self) -> ColorTags:
        if self._color is None:
            raise RuntimeError("Color contract is not initialized")
        return self._color

    def _runtime(self) -> CvcudaTensorRTRuntime:
        if self._runtime_engine is None:
            raise RuntimeError("TensorRT runtime is not initialized")
        return self._runtime_engine

    def _processor(self) -> NvcodecFrameProcessor | FusedSdrFrameProcessor | HdrFrameProcessor:
        if self._frame_processor is None:
            raise RuntimeError("NVCodec frame processor is not initialized")
        return self._frame_processor

    def _decoder_instance(self) -> ThreadedDecoder:
        if self._decoder is None:
            raise RuntimeError("NVDEC decoder is not initialized")
        return self._decoder

    def _encoder_instance(self) -> PyNvEncoder:
        if self._encoder is None:
            raise RuntimeError("NVENC encoder is not initialized")
        return self._encoder

    def _packet_timeline(self) -> PacketTimeline:
        if self._timeline is None:
            raise RuntimeError("Video timeline is not initialized")
        return self._timeline

    def _working_output(self) -> Path:
        if self._working_output_path is None:
            raise RuntimeError("Working output path is not initialized")
        return self._working_output_path

    def _profile_collector(self) -> ProfileCollector:
        if self._profiler is None:
            raise RuntimeError("Stage profiler is not initialized")
        return self._profiler

    def _log(self, *values: object) -> None:
        if not self.config.quiet:
            print(*values, file=sys.stderr)

    def _log_verbose(self, *values: object) -> None:
        if self.config.verbose:
            print(*values, file=sys.stderr)
