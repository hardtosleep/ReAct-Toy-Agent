"""验证离线评测的指标边界、gold 映射及可复现性。"""
import json
from pathlib import Path

import pytest

from src.rag.chunking import Chunk
from src.rag.retriever import DocIndex
from src.retrieval_eval import main, map_evidence, render_report, run_matrix, score_ranking

ROOT = Path(__file__).resolve().parent.parent


def test_metrics_count_all_gold_and_include_misses():
    groups = [["a", "a-overlap"], ["b"]]
    result = score_ranking(["noise", "a", "other", "b"], groups)
    assert result["recall_at_3"] == pytest.approx(1 / 3)
    assert result["evidence_coverage_at_3"] == 0.5
    assert result["reciprocal_rank"] == 0.5
    assert result["first_rank"] == 2
    missed = score_ranking([], groups)
    assert missed["reciprocal_rank"] == 0
    assert missed["first_rank"] is None


def test_mrr_is_not_truncated_at_three():
    result = score_ranking(["n1", "n2", "n3", "gold"], [["gold"]])
    assert result["recall_at_3"] == 0
    assert result["reciprocal_rank"] == 0.25
    assert result["first_rank"] == 4


def test_gold_is_remapped_and_duplicate_overlap_is_one_evidence():
    def chunk(cid, text):
        return Chunk(cid, "d01", "a.md", "标题", None, 1, text)

    evidence = [{"document": "a.md", "quote": "正确证据"}]
    first = DocIndex([chunk("old", "正确证据正文")])
    second = DocIndex([chunk("new1", "正确证据"), chunk("new2", "重叠正确证据")])
    assert map_evidence(first, evidence) == [["old"]]
    mapped = map_evidence(second, evidence)
    assert mapped == [["new1", "new2"]]
    result = score_ranking(["new1"], mapped)
    assert result["recall_at_3"] == 0.5
    assert result["evidence_coverage_at_3"] == 1
    with pytest.raises(ValueError, match="无法映射"):
        map_evidence(first, [{"document": "a.md", "quote": "资料已改动"}])


def test_repository_matrix_is_repeatable_and_maps_every_evidence():
    args = (ROOT / "examples/docs", ROOT / "eval/dataset.jsonl", ROOT / "eval/retrieval_gold.jsonl")
    first = run_matrix(*args)
    assert run_matrix(*args) == first
    assert first["question_count"] == 20
    assert len(first["configurations"]) == 6
    for config in first["configurations"]:
        assert len(config["cases"]) == 20
        assert all(item["chunk_ids"] for case in config["cases"] for item in case["evidence"])
        assert all(case["id"] != "D07" for case in config["cases"])


def test_missing_annotation_fails_instead_of_shrinking_denominator(tmp_path):
    rows = (ROOT / "eval/retrieval_gold.jsonl").read_text(encoding="utf-8").splitlines()
    gold = tmp_path / "incomplete.jsonl"
    gold.write_text("\n".join(rows[:-1]), encoding="utf-8")
    missing_id = json.loads(rows[-1])["id"]
    with pytest.raises(ValueError, match=f"缺少 gold.*{missing_id}"):
        run_matrix(ROOT / "examples/docs", ROOT / "eval/dataset.jsonl", gold)


def test_cli_writes_auditable_outputs_and_rejects_shared_path(tmp_path):
    output, report = tmp_path / "details.json", tmp_path / "summary.md"
    args = ["--docs", str(ROOT / "examples/docs"), "--dataset", str(ROOT / "eval/dataset.jsonl"),
            "--gold", str(ROOT / "eval/retrieval_gold.jsonl"), "--output", str(output), "--report", str(report)]
    assert main(args) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["code_sha256"]["retrieval_eval.py"]
    assert result["status"] == "official"
    assert "正式题集的全部 20 道" in report.read_text(encoding="utf-8")
    before = output.read_bytes()
    args[-1] = str(output)
    assert main(args) == 2
    assert output.read_bytes() == before


def test_candidate_questions_are_reported_separately():
    folder = ROOT / "eval/candidates/retrieval"
    result = run_matrix(ROOT / "examples/docs", folder / "questions.jsonl", folder / "gold.jsonl")
    assert result["status"] == "pilot"
    assert "试跑报告" in render_report(result)
