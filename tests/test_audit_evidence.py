import csv
import json

import pytest

from scripts.audit_evidence import main


@pytest.fixture
def audit_args(tmp_path):
    details = tmp_path / "details.json"
    cases = [{"id": "D01", "evidence": [{"chunk_ids": ["a", "b"]}, {"chunk_ids": ["c"]}]}]
    details.write_text(json.dumps({"question_count": 1, "configurations": [
        {"chunk_size": 300, "overlap": 80, "cases": []},
        {"chunk_size": 500, "overlap": 80, "cases": cases},
    ]}), encoding="utf-8")
    for group, chunks in (("A1", ["a", "b"]), ("A2", ["b", "c"]), ("A5", [])):
        folder = tmp_path / group
        folder.mkdir()
        (folder / "metrics.csv").write_text("id,run_id\nW01,unused\nD01,trial\n", encoding="utf-8")
        events = [
            {"kind": "start", "question_id": "D01"},
            {"kind": "retrieval", "chunk_ids": ["a", "b", "c"]},
            {"kind": "end", "sources": [{"chunk_id": chunk} for chunk in chunks]},
        ]
        (folder / "trial.jsonl").write_text(
            "\n".join(json.dumps(dict(event, run_id="trial")) for event in events), encoding="utf-8")
    return ["--results-dir", str(tmp_path), "--trace-dir", str(tmp_path), "--details", str(details),
            "--groups", "A1", "A2", "A5"]


def test_audit_uses_only_cited_chunks_and_counts_each_evidence_once(tmp_path, audit_args):
    assert main(audit_args) == 0
    with (tmp_path / "evidence.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["group"], row["covered"], row["all_covered"]) for row in rows] == [
        ("A1", "1", "False"), ("A2", "2", "True"), ("A5", "0", "False")]
    assert rows[0]["missing_evidence_indices"] == "2"


@pytest.mark.parametrize("filename,content", [
    ("metrics.csv", "id,run_id\nW01,unused\n"),
    ("metrics.csv", "id,run_id\nD01,trial\nD01,trial\n"),
    ("trial.jsonl", '{"kind":"start","question_id":"D01","run_id":"trial"}'),
])
def test_incomplete_or_duplicate_input_never_shrinks_denominator(tmp_path, audit_args, filename, content):
    (tmp_path / "A1" / filename).write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit) as failure:
        main(audit_args)
    assert failure.value.code == 2
    assert not (tmp_path / "evidence.csv").exists()
