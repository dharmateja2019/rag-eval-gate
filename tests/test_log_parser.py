from pathlib import Path

import pytest

from rag_eval_gate.log_parser import (
    filter_failed,
    latency_by_prompt_version,
    percentile,
    read_jsonl,
    tool_names_by_run,
)

SAMPLE = Path(__file__).parent.parent / "data" / "sample_runs.json"


@pytest.fixture(scope="session")
def records() -> list[dict]:
    """Session scope: load the dataset once, reuse across all tests."""
    return list(read_jsonl(SAMPLE))


@pytest.mark.smoke
def test_loads_all_ten_records(records):
    assert len(records) == 10


@pytest.mark.smoke
def test_filter_failed_returns_only_non_ok(records):
    failed = filter_failed(records)
    assert {r["run_id"] for r in failed} == {"r03", "r08"}


@pytest.mark.smoke
def test_latency_groups_exclude_failed_runs(records):
    stats = latency_by_prompt_version(records)
    assert stats["v1"]["count"] == 4
    assert stats["v2"]["count"] == 4
    assert stats["v2"]["p50"] < stats["v1"]["p50"]


@pytest.mark.smoke
def test_tool_names_by_run(records):
    mapping = tool_names_by_run(records)
    assert mapping["r02"] == ["lookup_order", "check_refund_policy"]
    assert mapping["r05"] == []


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("values", "pct", "expected"),
    [
        ([1], 50, 1),
        ([1, 2, 3, 4], 50, 2),
        ([1, 2, 3, 4], 95, 4),
        ([5, 1, 3], 100, 5),
    ],
)
def test_percentile(values, pct, expected):
    assert percentile(values, pct) == expected


@pytest.mark.smoke
def test_percentile_empty_raises():
    with pytest.raises(ValueError):
        percentile([], 50)


@pytest.mark.smoke
@pytest.mark.parametrize(
    "line",
    ['{"run_id": "x"', "not json", "[1, 2, 3]", ""],
)
def test_bad_lines_are_skipped(tmp_path, line):
    f = tmp_path / "bad.json"
    f.write_text(line + '\n{"run_id": "ok1"}\n', encoding="utf-8")
    assert [r["run_id"] for r in read_jsonl(f)] == ["ok1"]


@pytest.mark.smoke
def test_bad_line_raises_in_strict_mode(tmp_path):
    f = tmp_path / "bad.json"
    f.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError):
        list(read_jsonl(f, skip_bad_lines=False))
