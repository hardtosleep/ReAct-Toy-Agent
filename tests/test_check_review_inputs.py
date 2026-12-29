"""人工复核输入检查脚本的单测：齐备/缺失/未填/分歧未仲裁四种状态。"""
import csv
import json

import pytest

from scripts.check_review_inputs import check, main

GROUPS = [f"A{number}" for number in range(1, 6)]
METRICS_FIELDS = [
    "id", "run_id", "category", "question", "answer", "correct", "strict_correct",
    "termination_reason", "steps", "retrieval_count", "source_count", "source_ids",
    "require_source", "citation_ok", "invalid_citations",
]
SAMPLE_FIELDS = ["id", "category", "question", "answer", "auto_correct",
                 "expect_keywords", "human_correct", "note"]
LABEL_FIELDS = ["group", "id", "run_id", "question", "auto_label", "evidence",
                "human_label", "human_label_b", "arbitration", "human_note", "final_label"]


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture()
def complete(tmp_path):
    results, traces, evaluation = tmp_path / "results", tmp_path / "traces", tmp_path / "eval"
    evaluation.mkdir()
    dataset = evaluation / "dataset.jsonl"
    questions = ["题目甲", "题目乙", "题目丙"]
    with dataset.open("w", encoding="utf-8") as handle:
        for number, question in enumerate(questions, 1):
            handle.write(json.dumps({"id": f"D{number:02d}", "question": question},
                                   ensure_ascii=False) + "\n")

    label_rows = []
    for group in GROUPS:
        folder = results / group
        (traces / group).mkdir(parents=True, exist_ok=True)
        folder.mkdir(parents=True, exist_ok=True)
        metrics = []
        for number, question in enumerate(questions, 1):
            run_id = f"run-{group}-{number}"
            metrics.append({
                "id": f"D{number:02d}", "run_id": run_id, "category": "doc_single",
                "question": question, "answer": f"答案{number}", "correct": "True",
                "strict_correct": "True", "termination_reason": "finished", "steps": "1",
                "retrieval_count": "1", "source_count": "1", "source_ids": "S1",
                "require_source": "True", "citation_ok": "True", "invalid_citations": "",
            })
            (traces / group / f"{run_id}.jsonl").write_text("", encoding="utf-8")
            label_rows.append({
                "group": group, "id": f"D{number:02d}", "run_id": run_id,
                "question": question, "auto_label": "F7", "evidence": "示例",
                "human_label": "F7", "human_label_b": "", "arbitration": "",
                "human_note": "", "final_label": "",
            })
        write_csv(folder / "metrics.csv", METRICS_FIELDS, metrics)
        write_csv(folder / "review_sample.csv", SAMPLE_FIELDS, [{
            "id": "D01", "category": "doc_single", "question": questions[0],
            "answer": "答案1", "auto_correct": "True", "expect_keywords": "答案",
            "human_correct": "True", "note": "",
        }])

    labels = evaluation / "labels.csv"
    reviewer_b = results / "reviewer_b.csv"
    write_csv(labels, LABEL_FIELDS, label_rows)
    write_csv(reviewer_b, LABEL_FIELDS, [
        {**row, "human_label": "F7", "human_label_b": "", "final_label": ""}
        for row in label_rows
    ])
    return {
        "results": results, "traces": traces, "labels": labels,
        "reviewer_b": reviewer_b, "dataset": dataset,
    }


def args_of(paths, extra=()):
    return [
        "--results-dir", str(paths["results"]), "--trace-dir", str(paths["traces"]),
        "--labels", str(paths["labels"]), "--reviewer-b", str(paths["reviewer_b"]),
        "--dataset", str(paths["dataset"]), *extra,
    ]


def test_complete_inputs_are_ready(complete, capsys):
    assert main(args_of(complete)) == 0
    assert "齐备，可出汇总" in capsys.readouterr().out
    result = check(complete["results"], complete["traces"], complete["labels"],
                   complete["reviewer_b"], complete["dataset"])
    assert result["ready"] and result["manual"]["rows"] == 15
    assert all(entry["reviewed"] == 1 for entry in result["groups"].values())


def test_missing_group_is_reported(complete, capsys):
    folder = complete["results"] / "A3"
    for name in ("metrics.csv", "review_sample.csv"):
        (folder / name).unlink()
    folder.rmdir()
    assert main(args_of(complete)) == 1
    out = capsys.readouterr().out
    assert "A3 逐题结果" in out and "缺少" in out


def test_unfilled_human_correct_is_reported(complete, capsys):
    path = complete["results"] / "A2" / "review_sample.csv"
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["human_correct"] = ""
    write_csv(path, SAMPLE_FIELDS, rows)
    assert main(args_of(complete)) == 1
    assert "human_correct 还有 1/1 条未填" in capsys.readouterr().out


def test_missing_second_reviewer_is_reported(complete, capsys):
    complete["reviewer_b"].unlink()
    assert main(args_of(complete)) == 1
    assert "第二份独立标注" in capsys.readouterr().out


def test_unarbitrated_disagreement_is_reported(complete, capsys):
    path = complete["reviewer_b"]
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["human_label"] = "F9"
    write_csv(path, LABEL_FIELDS, rows)
    assert main(args_of(complete)) == 1
    out = capsys.readouterr().out
    assert "分歧未填 arbitration" in out
    result = check(complete["results"], complete["traces"], complete["labels"],
                   path, complete["dataset"])
    assert result["manual"]["disagreements"] == 1


def test_missing_traces_are_counted(complete, capsys):
    (complete["traces"] / "A5" / "run-A5-2.jsonl").unlink()
    assert main(args_of(complete)) == 1
    assert "1 条运行找不到轨迹文件" in capsys.readouterr().out


def test_json_output_is_machine_readable(complete, capsys):
    assert main(args_of(complete, ["--json"])) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ready"] and payload["groups"]["A1"]["rows"] == 3
    assert len(payload["next_steps"]) == 2
