import csv
import json
from pathlib import Path

import pytest

from scripts.annotate_failures import guess_label, main, read_csv


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric(name: str, **overrides) -> dict:
    return {
        "id": name, "run_id": "run-" + name, "question": "问题", "answer": "答案",
        "correct": True, "termination_reason": "finished", "steps": 1,
        "require_source": True, "citation_ok": True, "invalid_citations": "", **overrides,
    }


@pytest.mark.parametrize("reason,expected", [
    ("max_steps", "F7"), ("stall", "F4"), ("parse_errors", "F3"), ("llm_error", "API"),
])
def test_termination_before_missing_source(reason, expected):
    row = metric("D01", correct=False, termination_reason=reason, citation_ok=False)
    assert guess_label(row)[0] == expected


def test_single_csv_checks_sources_even_on_correct_content(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_rows(Path("results/metrics.csv"), [
        metric("valid"), metric("missing", citation_ok=False),
        metric("fake", invalid_citations="S99"), metric("refusal", steps=0, require_source=False),
        metric("unsure", correct=False),
    ])
    assert main([]) == 0
    rows = read_csv(Path("eval/labels.csv"))
    assert [(row["id"], row["auto_label"]) for row in rows] == [
        ("missing", "F9"), ("fake", "F8"), ("unsure", ""),
    ]
    assert all(not row["final_label"] and not row["trace_path"] for row in rows)
    assert "一致率 待复核" in Path("results/review_summary.md").read_text(encoding="utf-8")


def test_multi_group_trace_sample_and_independent_review(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    traces = Path("traces")
    traces.mkdir()
    for number in range(1, 6):
        directory = Path(f"results/A{number}")
        run_id = f"run-{number}"
        record = metric("same-id", run_id=run_id, correct=number != 2)
        write_rows(directory / "metrics.csv", [record])
        write_rows(directory / "review_sample.csv", [{
            "id": record["id"], "question": record["question"], "answer": record["answer"],
            "auto_correct": record["correct"], "human_correct": {1: False, 2: True, 3: True}.get(number, ""),
        }])
        (traces / f"{run_id}.jsonl").write_text(json.dumps({
            "kind": "observation", "tool_ok": True, "action": "search_docs", "run_id": run_id,
        }), encoding="utf-8")
    args = ["--results-dir", "results"]
    assert main(args) == 0
    out = Path("eval/labels.csv")
    rows = read_csv(out)
    assert [(row["group"], row["run_id"]) for row in rows] == [("A1", "run-1"), ("A2", "run-2")]
    assert all(row["actions"] == "search_docs" for row in rows)
    assert rows[0]["trace_path"] == "traces/run-1.jsonl"
    other = Path("other.csv")
    write_rows(other, [dict(rows[1], human_label="OK"), dict(rows[0], human_label="F2")])
    rows[0]["human_label"] = "F1"
    rows[1]["human_label"] = "OK"
    write_rows(out, rows)
    assert main([*args, "--reviewer-b", str(other)]) == 0
    rows = read_csv(out)
    assert [row["final_label"] for row in rows] == ["", "OK"]
    rows[0]["arbitration"] = "F6"
    write_rows(out, rows)
    assert main(args) == 0
    assert read_csv(out)[0]["final_label"] == "F6"
    report = Path("results/review_summary.md").read_text(encoding="utf-8")
    assert "| 合计 | 5 | 5 | 3 | 1 | 1 | 66.7% |" in report
    assert "一致率 50.0%" in report and "已仲裁 1 条" in report


def test_cannot_overwrite_another_run_with_review(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_rows(Path("metrics.csv"), [metric("D1", correct=False)])
    out = Path("labels.csv")
    write_rows(out, [dict(metric("D1", run_id="old"), human_label="F1")])
    with pytest.raises(ValueError, match="其他运行"):
        main(["--csv", "metrics.csv", "--out", str(out)])
    assert read_csv(out)[0]["human_label"] == "F1"


def test_prevent_stale_sample_pairing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_rows(Path("metrics.csv"), [metric("D1", correct=False)])
    write_rows(Path("review_sample.csv"), [dict(metric("D1", answer="旧回答"), auto_correct=False)])
    with pytest.raises(ValueError, match="不符"):
        main(["--csv", "metrics.csv"])
