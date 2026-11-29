from pathlib import Path

import pytest

from benchmarks.scripts.dynamic_shapes.contract import (
    LARGE,
    SIZES,
    SMALL,
    classify,
    declaration,
    load_declaration,
    select,
    sha,
    write,
)


@pytest.mark.parametrize(
    ("plan", "shape", "index"),
    [
        ("A-720p", SMALL, 0),
        ("A-1080p", LARGE, 0),
        ("B", SMALL, 0),
        ("B", LARGE, 1),
        ("C", SMALL, 0),
        ("C", LARGE, 0),
    ],
)
def test_selects_resolution_before_binding(plan, shape, index):
    assert select(declaration(plan), shape) == index


@pytest.mark.parametrize(
    "shape",
    [
        (1, 3, 360, 640),
        (1, 3, 1440, 2560),
        (1, 3, 900, 1600),
        (1, 3, 1080, 1280),
        (1, 3, 721, 1280),
        (2, 3, 720, 1280),
    ],
)
def test_in_bounds_alone_does_not_admit_an_input(shape):
    with pytest.raises(ValueError, match="Unsupported shape"):
        select(declaration("C"), shape)


@pytest.mark.parametrize("key", ["scale", "alignment", "allowed", "profiles", "input", "dtype"])
def test_modified_sidecar_geometry_is_rejected(key):
    with pytest.raises(ValueError, match="shape declaration"):
        select({**declaration("B"), key: None}, SMALL)


def test_stale_engine_or_graph_is_rejected(tmp_path: Path):
    engine = tmp_path / "B.engine"
    graph = tmp_path / "span.mixed.onnx"
    engine.write_bytes(b"plan")
    graph.write_bytes(b"graph")
    write(
        Path(f"{engine}.json"),
        {
            "engine_sha256": sha(engine),
            "onnx_sha256": sha(graph),
            "contract": declaration("B"),
        },
    )
    assert load_declaration(engine, LARGE)[1] == 1
    graph.write_bytes(b"another graph")
    with pytest.raises(ValueError, match="ONNX SHA"):
        load_declaration(engine, LARGE)
    engine.write_bytes(b"another plan")
    with pytest.raises(ValueError, match="engine SHA"):
        load_declaration(engine, LARGE)


def rows(fps, memory, rounds=3):
    return [
        {
            "size": size,
            "mode": mode,
            "round": i + 1,
            "fps": 100 if mode == "A" else fps[i],
            "peak_pid_mib": 100 if mode == "A" else memory,
            "valid": True,
        }
        for size in SIZES
        for i in range(rounds)
        for mode in ("A", "B")
    ]


@pytest.mark.parametrize(
    ("fps", "memory", "expected"),
    [
        (97, 110, "pass"),
        (96, 109, "fail"),
        (99, 111, "fail"),
        (100, None, "inconclusive"),
    ],
)
def test_limits_apply_per_resolution(fps, memory, expected):
    result = classify(rows([fps] * 3, memory), "B", final=False)
    assert [v["status"] for v in result.values()] == [expected, expected]


def test_ambiguous_pairs_request_two_balanced_repeats_not_a_lucky_median():
    for n, final, expected in [(3, False, "repeat"), (5, True, "inconclusive")]:
        result = classify(rows([96, 99, 99, 99, 99][:n], 100, n), "B", final=final)
        assert result["1080p"]["status"] == expected


def test_invalid_telemetry_and_missing_rounds_are_not_publishable():
    data = rows([100] * 3, 100)
    data[-1]["valid"] = False
    assert classify(data, "B", final=False)["1080p"]["status"] == "inconclusive"
    with pytest.raises(ValueError, match="complete paired rounds"):
        classify(data[:-1], "B", final=False)
    with pytest.raises(ValueError, match="Duplicate"):
        classify(data + data[:1], "B", final=False)
