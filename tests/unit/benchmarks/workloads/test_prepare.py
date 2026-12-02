from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.scripts.workloads.prepare import (
    WorkloadError,
    _validate_onnx_export_metadata,
    _validate_onnx_operators,
    build_ffmpeg_command,
    build_model_commands,
    download_source,
    load_manifest,
    sha256_file,
    validate_manifest,
    validate_video_probe,
    verify_source_file,
)
from trtvideo.models.export_conformance import (
    EXPORT_CONFORMANCE_SCHEMA_VERSION,
    EXPORT_CONTRACT_METADATA_KEY,
    EXPORT_CONTRACT_METADATA_VALUE,
    EXPORT_SCALE_METADATA_KEY,
)

MANIFEST_PATH = Path("benchmarks/workloads/realesrgan_x2plus_madrid.json")
SPAN_MANIFEST_PATH = Path("benchmarks/workloads/liveaction_span_madrid.json")


@pytest.fixture
def manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_manifest_is_valid(manifest: dict) -> None:
    validate_manifest(manifest)


def test_span_manifest_is_valid() -> None:
    validate_manifest(json.loads(SPAN_MANIFEST_PATH.read_text(encoding="utf-8")))


def test_workload_benchmark_contract_versions_are_explicit() -> None:
    realesrgan = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    span = json.loads(SPAN_MANIFEST_PATH.read_text(encoding="utf-8"))

    assert realesrgan["benchmark"]["contract_version"] == 2
    assert realesrgan["benchmark"]["measured_frames"] == 1000
    assert realesrgan["benchmark"]["warmup_frames"] == 30
    assert span["benchmark"]["contract_version"] == 2
    assert span["benchmark"]["measured_frames"] == 1000
    assert span["benchmark"]["warmup_frames"] == 100
    assert realesrgan["model"]["scale"] == 2
    assert span["model"]["scale"] == 2
    assert (
        realesrgan["model"]["export_conformance"]["contract_version"]
        == EXPORT_CONFORMANCE_SCHEMA_VERSION
    )
    assert (
        span["model"]["export_conformance"]["contract_version"] == EXPORT_CONFORMANCE_SCHEMA_VERSION
    )


def test_canonical_workloads_share_pinned_madrid_media_contract() -> None:
    realesrgan = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    span = json.loads(SPAN_MANIFEST_PATH.read_text(encoding="utf-8"))

    assert realesrgan["clip"] == span["clip"]
    assert realesrgan["clip"]["source"] == {
        "url": "https://commons.wikimedia.org/wiki/Special:Redirect/file/Madrid-2021-05-06.webm",
        "sha256": "ac70e498797426cb40a278c19c53b8305ce42a9786c25e99544b7084aa5f744d",
        "size_bytes": 175932820,
        "license": "CC0-1.0",
        "license_reference": "https://commons.wikimedia.org/wiki/File:Madrid-2021-05-06.webm",
        "attribution": "Madrid-2021-05-06 by Nicolas Vigier",
    }
    assert realesrgan["clip"]["temporal_sampling"] == {
        "source_fps": "19001/317",
        "method": "drop",
        "round": "near",
    }


def test_quality_frame_indices_remain_on_full_canonical_clip() -> None:
    for path in (MANIFEST_PATH, SPAN_MANIFEST_PATH):
        workload = json.loads(path.read_text(encoding="utf-8"))
        assert workload["quality"]["model_space"]["frame_indices"] == [0, 499, 999]
        assert workload["quality"]["product_output"]["frame_indices"] == [0, 499, 999]


@pytest.mark.parametrize("section", ["model_space", "product_output"])
def test_quality_frame_indices_reject_json_booleans(manifest: dict, section: str) -> None:
    manifest["quality"][section]["frame_indices"][0] = False
    with pytest.raises(WorkloadError, match="frame_indices"):
        validate_manifest(manifest)


@pytest.mark.parametrize(
    ("section", "key", "invalid"),
    [
        ("benchmark", "extra_runs_on_spread", True),
        ("benchmark", "idle_seconds", float("inf")),
        ("benchmark", "spread_threshold", False),
        ("product_thresholds", "psnr_min_db", float("nan")),
        ("model_thresholds", "rmse", float("inf")),
    ],
)
def test_rejects_non_numeric_policy_values(manifest: dict, section: str, key: str, invalid) -> None:
    groups = {
        "benchmark": manifest["benchmark"],
        "product_thresholds": manifest["quality"]["product_output"]["thresholds"],
        "model_thresholds": manifest["quality"]["model_space"]["inference"]["output_thresholds"],
    }
    groups[section][key] = invalid
    with pytest.raises(WorkloadError, match=key):
        validate_manifest(manifest)


def test_manifest_rejects_non_sha256(manifest: dict) -> None:
    invalid = copy.deepcopy(manifest)
    invalid["clip"]["source"]["sha256"] = "pending"

    with pytest.raises(WorkloadError, match="lowercase SHA256"):
        validate_manifest(invalid)


def test_manifest_rejects_path_outside_repository(manifest: dict) -> None:
    invalid = copy.deepcopy(manifest)
    invalid["model"]["weights_path"] = "../weights.pth"

    with pytest.raises(WorkloadError, match="inside the repository"):
        validate_manifest(invalid)


def test_manifest_rejects_missing_measurement_contract(manifest: dict) -> None:
    invalid = copy.deepcopy(manifest)
    del invalid["benchmark"]["warmup_frames"]

    with pytest.raises(WorkloadError, match="benchmark fields are missing"):
        validate_manifest(invalid)


def test_manifest_rejects_missing_export_conformance_contract(manifest: dict) -> None:
    invalid = copy.deepcopy(manifest)
    del invalid["model"]["export_conformance"]

    with pytest.raises(WorkloadError, match="export_conformance"):
        validate_manifest(invalid)


def test_manifest_rejects_invalid_model_scale(manifest: dict) -> None:
    invalid = copy.deepcopy(manifest)
    invalid["model"]["scale"] = True

    with pytest.raises(WorkloadError, match="model.scale"):
        validate_manifest(invalid)


def test_manifest_rejects_invalid_benchmark_contract_version(manifest: dict) -> None:
    invalid = copy.deepcopy(manifest)
    invalid["benchmark"]["contract_version"] = True

    with pytest.raises(
        WorkloadError,
        match="benchmark.contract_version",
    ):
        validate_manifest(invalid)


def test_manifest_rejects_temporal_upsampling_declared_as_drop(manifest: dict) -> None:
    invalid = copy.deepcopy(manifest)
    invalid["clip"]["temporal_sampling"]["source_fps"] = "12/1"

    with pytest.raises(WorkloadError, match="cannot be lower"):
        validate_manifest(invalid)


def test_manifest_rejects_unknown_temporal_sampling_method(manifest: dict) -> None:
    invalid = copy.deepcopy(manifest)
    invalid["clip"]["temporal_sampling"]["method"] = "interpolate"

    with pytest.raises(WorkloadError, match="must be 'drop'"):
        validate_manifest(invalid)


def test_load_manifest_rejects_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text("{", encoding="utf-8")

    with pytest.raises(WorkloadError, match="Cannot read workload manifest"):
        load_manifest(path)


def test_sha256_file_streams_file(tmp_path: Path) -> None:
    path = tmp_path / "asset.bin"
    path.write_bytes(b"benchmark")

    assert sha256_file(path) == "0e89820860c342f2c7ec694d144023b10301c2accdd078cb5167a06d0c3d5bcc"


def test_verify_source_file_rejects_checksum_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "asset.bin"
    path.write_bytes(b"benchmark")
    source = {"size_bytes": 9, "sha256": "0" * 64}

    with pytest.raises(WorkloadError, match="Checksum mismatch"):
        verify_source_file(path, source)


def test_download_source_reuses_valid_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "asset.bin"
    path.write_bytes(b"benchmark")
    source = {
        "url": "https://example.invalid/asset.bin",
        "size_bytes": 9,
        "sha256": "0e89820860c342f2c7ec694d144023b10301c2accdd078cb5167a06d0c3d5bcc",
    }

    def fail_urlopen(*args, **kwargs):
        raise AssertionError("valid existing source must not trigger a download")

    monkeypatch.setattr("urllib.request.urlopen", fail_urlopen)
    download_source(source, path, force=False)


def test_download_source_promotes_complete_partial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "asset.bin"
    partial = tmp_path / "asset.bin.part"
    partial.write_bytes(b"benchmark")
    source = {
        "url": "https://example.invalid/asset.bin",
        "size_bytes": 9,
        "sha256": "0e89820860c342f2c7ec694d144023b10301c2accdd078cb5167a06d0c3d5bcc",
    }

    def fail_urlopen(*args, **kwargs):
        raise AssertionError("complete partial source must not trigger a download")

    monkeypatch.setattr("urllib.request.urlopen", fail_urlopen)
    download_source(source, path, force=False)

    assert path.read_bytes() == b"benchmark"
    assert not partial.exists()


def test_build_ffmpeg_command_pins_media_contract(manifest: dict, tmp_path: Path) -> None:
    variant = manifest["clip"]["variants"][0]
    command = build_ffmpeg_command(
        manifest,
        tmp_path / "source.mov",
        variant,
        tmp_path / "output.mp4",
    )

    assert command[0] == "ffmpeg"
    assert "fps=fps=24/1:round=near,scale=1280:720:flags=lanczos,setsar=1" in command
    assert command[command.index("-frames:v") + 1] == "1000"
    assert "-r" not in command
    assert command[command.index("-pix_fmt") + 1] == "yuv420p"
    assert command[command.index("-x264-params") + 1] == (
        "keyint=24:min-keyint=24:scenecut=0:bframes=3:"
        "colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited"
    )


def test_build_model_commands_use_static_variants(manifest: dict, tmp_path: Path) -> None:
    commands = build_model_commands(manifest, tmp_path)

    assert commands[0][0] == "export-onnx"
    assert commands[0][commands[0].index("--name") + 1] == "realesrgan_x2plus"
    assert commands[0][commands[0].index("--conformance-report") + 1].endswith(
        "realesrgan_x2plus.export-conformance.json"
    )
    assert [command[0] for command in commands[1:]] == ["prepare-onnx", "prepare-onnx"]
    assert all("fp16" in command for command in commands[1:])


def _onnx_model_with(operator: str) -> SimpleNamespace:
    return SimpleNamespace(graph=SimpleNamespace(node=[SimpleNamespace(op_type=operator)]))


def _onnx_model_with_metadata(metadata: dict[str, str]) -> SimpleNamespace:
    return SimpleNamespace(
        metadata_props=[SimpleNamespace(key=key, value=value) for key, value in metadata.items()]
    )


def test_verify_onnx_rejects_incompatible_space_to_depth(tmp_path: Path) -> None:
    path = tmp_path / "legacy-realesrgan.onnx"

    with pytest.raises(WorkloadError, match="incompatible SpaceToDepth"):
        _validate_onnx_operators(_onnx_model_with("SpaceToDepth"), path)


def test_verify_onnx_allows_span_depth_to_space(tmp_path: Path) -> None:
    path = tmp_path / "span.onnx"

    _validate_onnx_operators(_onnx_model_with("DepthToSpace"), path)


def test_verify_onnx_rejects_stale_export_metadata(tmp_path: Path) -> None:
    path = tmp_path / "legacy.onnx"

    with pytest.raises(WorkloadError, match="export contract is missing or stale"):
        _validate_onnx_export_metadata(
            _onnx_model_with_metadata({"other": "value"}),
            path,
            scale=2,
        )


def test_verify_onnx_accepts_current_export_metadata(tmp_path: Path) -> None:
    _validate_onnx_export_metadata(
        _onnx_model_with_metadata(
            {
                EXPORT_CONTRACT_METADATA_KEY: EXPORT_CONTRACT_METADATA_VALUE,
                EXPORT_SCALE_METADATA_KEY: "2",
            }
        ),
        tmp_path / "current.onnx",
        scale=2,
    )


def test_verify_onnx_rejects_stale_export_scale(tmp_path: Path) -> None:
    with pytest.raises(WorkloadError, match="export scale is missing or stale"):
        _validate_onnx_export_metadata(
            _onnx_model_with_metadata(
                {
                    EXPORT_CONTRACT_METADATA_KEY: EXPORT_CONTRACT_METADATA_VALUE,
                    EXPORT_SCALE_METADATA_KEY: "4",
                }
            ),
            tmp_path / "wrong-scale.onnx",
            scale=2,
        )


def test_validate_video_probe_accepts_canonical_clip(manifest: dict) -> None:
    clip = manifest["clip"]
    variant = clip["variants"][0]
    probe = {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1280,
                "height": 720,
                "pix_fmt": "yuv420p",
                "r_frame_rate": "24/1",
                "avg_frame_rate": "24/1",
                "nb_frames": "1000",
                "nb_read_frames": "1000",
                "has_b_frames": 2,
                "sample_aspect_ratio": "1:1",
                "color_range": "tv",
                "color_space": "bt709",
                "color_transfer": "bt709",
                "color_primaries": "bt709",
            }
        ],
        "format": {"duration": "41.666667"},
    }

    validate_video_probe(probe, variant=variant, clip=clip)


def test_validate_video_probe_rejects_wrong_b_frame_depth(manifest: dict) -> None:
    clip = manifest["clip"]
    variant = clip["variants"][0]
    probe = {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1280,
                "height": 720,
                "pix_fmt": "yuv420p",
                "r_frame_rate": "24/1",
                "avg_frame_rate": "24/1",
                "nb_frames": "1000",
                "nb_read_frames": "1000",
                "has_b_frames": 0,
                "sample_aspect_ratio": "1:1",
                "color_range": "tv",
                "color_space": "bt709",
                "color_transfer": "bt709",
                "color_primaries": "bt709",
            }
        ],
        "format": {"duration": "41.666667"},
    }

    with pytest.raises(WorkloadError, match="has_b_frames"):
        validate_video_probe(probe, variant=variant, clip=clip)


def test_validate_video_probe_rejects_extra_stream(manifest: dict) -> None:
    clip = manifest["clip"]
    variant = clip["variants"][0]
    probe = {"streams": [{"codec_type": "video"}, {"codec_type": "audio"}]}

    with pytest.raises(WorkloadError, match="exactly one stream"):
        validate_video_probe(probe, variant=variant, clip=clip)
