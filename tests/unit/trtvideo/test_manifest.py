import pytest

from trtvideo.models.export_conformance import ExportConformanceError, infer_upscale_scale
from trtvideo.models.manifest import make_upscale_model_spec


def test_make_upscale_model_spec() -> None:
    spec = make_upscale_model_spec(
        name="span",
        input_name="input",
        output_name="output",
        input_shape=(1, 3, 720, 1280),
        output_shape=(1, 3, 1440, 2560),
        input_dtype="fp16",
        output_dtype="fp16",
    )

    assert spec.name == "span"
    assert spec.task == "upscale"
    assert spec.scale == 2
    assert spec.inputs[0].dtype == "fp16"
    assert spec.outputs[0].shape == (1, 3, 1440, 2560)


@pytest.mark.parametrize(
    ("input_shape", "output_shape"),
    [
        ((1, 3, 720), (1, 3, 1440, 2560)),
        ((1, 3, 720, 1280), (1, 3, 1440)),
        ((True, 3, 720, 1280), (1, 3, 1440, 2560)),
        ((1, 3, 720.0, 1280), (1, 3, 1440, 2560)),
        ((1, 3, 720, 1280), (True, 3, 1440, 2560)),
        ((1, 3, 720, 1280), (1, 3, 1440, 2560.0)),
        ((0, 3, 720, 1280), (1, 3, 1440, 2560)),
        ((2, 3, 720, 1280), (1, 3, 1440, 2560)),
        ((1, 1, 720, 1280), (1, 3, 1440, 2560)),
        ((1, 3, 720, 1280), (1, 3, 1000, 2560)),
        ((1, 3, 720, 1280), (1, 3, 1440, 3840)),
    ],
)
def test_make_upscale_model_spec_rejects_invalid_shapes(
    input_shape: tuple[int, ...],
    output_shape: tuple[int, ...],
) -> None:
    with pytest.raises(ExportConformanceError):
        infer_upscale_scale(input_shape, output_shape)
    with pytest.raises(ValueError):
        make_upscale_model_spec(
            name="bad",
            input_name="input",
            output_name="output",
            input_shape=input_shape,
            output_shape=output_shape,
        )


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_static_scale_agrees_across_manifest_and_export(scale: int) -> None:
    source = (1, 3, 5, 7)
    target = (1, 3, 5 * scale, 7 * scale)
    spec = make_upscale_model_spec(
        name="model", input_name="x", output_name="y", input_shape=source, output_shape=target
    )
    assert spec.scale == infer_upscale_scale(source, target) == scale
