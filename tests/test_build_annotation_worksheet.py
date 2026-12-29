"""标注工作表脚本的回归测试：只整理证据、不泄露自动判定、缺轨迹可降级。"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_annotation_worksheet as worksheet  # noqa: E402

FIELDS = ["group", "id", "run_id", "question", "answer", "trace_path",
          "actions", "auto_label", "evidence"]


def write_labels(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_trace(path: Path, events: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events),
                    encoding="utf-8")


def sample_row(**overrides) -> dict:
    row = {
        "group": "A1", "id": "D01", "run_id": "run-001",
        "question": "测试问题", "answer": "测试回答 [S1]",
        "trace_path": "traces/A1/run-001.jsonl", "actions": "search_docs",
        "auto_label": "SECRET_AUTO_LABEL", "evidence": "SECRET_EVIDENCE",
    }
    row.update(overrides)
    return row


def events() -> list[dict]:
    return [
        {"kind": "start", "max_steps": 3, "tools": ["search_docs", "calculator"]},
        {"kind": "observation", "step": 1, "action": "search_docs",
         "action_input": {"query": "索引", "top_k": 3},
         "observation": json.dumps({"ok": True, "results": [
             {"source_id": "S1", "score": 2.69}, {"source_id": "S2", "score": 1.2}],
             "message": "引用时标注 source_id"}, ensure_ascii=False),
         "tool_ok": True},
        {"kind": "final", "citations": ["S1"], "invalid_citations": []},
        {"kind": "end", "termination_reason": "finished", "steps": 1,
         "parse_error_count": 0},
    ]


def test_build_hides_auto_judgement(tmp_path):
    labels = tmp_path / "labels.csv"
    trace_dir = tmp_path / "traces"
    write_labels(labels, [sample_row()])
    write_trace(trace_dir / "A1" / "run-001.jsonl", events())
    text = worksheet.build(labels, trace_dir, 700)
    assert "SECRET_AUTO_LABEL" not in text
    assert "SECRET_EVIDENCE" not in text
    assert "本表刻意不含" in text
    assert "共 1 条候选" in text
    assert "### [01] A1 / D01 / run-001" in text


def test_build_extracts_trajectory_evidence(tmp_path):
    labels = tmp_path / "labels.csv"
    trace_dir = tmp_path / "traces"
    write_labels(labels, [sample_row()])
    write_trace(trace_dir / "A1" / "run-001.jsonl", events())
    text = worksheet.build(labels, trace_dir, 700)
    assert "max_steps=3" in text
    assert "termination=finished" in text
    assert "search_docs(" in text
    assert "S1(2.69)" in text and "S2(1.2)" in text
    assert "引文：S1" in text
    assert "S1" in text and "无效引文：无" in text


def test_missing_trace_falls_back_to_actions(tmp_path):
    labels = tmp_path / "labels.csv"
    trace_dir = tmp_path / "traces"
    write_labels(labels, [sample_row(trace_path="")])
    text = worksheet.build(labels, trace_dir, 700)
    assert "轨迹文件未找到" not in text  # 无 trace_path 时不猜文件
    assert "动作：`search_docs`" in text


def test_trace_path_guessed_from_run_id(tmp_path):
    labels = tmp_path / "labels.csv"
    trace_dir = tmp_path / "traces"
    write_labels(labels, [sample_row(trace_path="")])
    write_trace(trace_dir / "A1" / "run-001.jsonl", events())
    text = worksheet.build(labels, trace_dir, 700)
    assert "termination=finished" in text


def test_no_observation_event_reported(tmp_path):
    labels = tmp_path / "labels.csv"
    trace_dir = tmp_path / "traces"
    write_labels(labels, [sample_row()])
    write_trace(trace_dir / "A1" / "run-001.jsonl", [events()[0], events()[-1]])
    text = worksheet.build(labels, trace_dir, 700)
    assert "无 observation 事件（未调用工具）" in text


def test_observation_brief_handles_error_and_bad_json():
    assert "error=boom" in worksheet.observation_brief('{"ok": false, "error": "boom"}', 200)
    assert "not json" in worksheet.observation_brief("not json", 200)
    assert "命中 无" in worksheet.observation_brief('{"ok": true, "results": []}', 200)


def test_main_writes_file_and_fails_on_missing_labels(tmp_path, monkeypatch):
    labels = tmp_path / "labels.csv"
    out = tmp_path / "worksheet.md"
    write_labels(labels, [sample_row(trace_path="")])
    assert worksheet.main(["--labels", str(labels), "--trace-dir", str(tmp_path),
                           "--out", str(out)]) == 0
    assert out.is_file() and "共 1 条候选" in out.read_text(encoding="utf-8")
    assert worksheet.main(["--labels", str(tmp_path / "nope.csv")]) == 1
