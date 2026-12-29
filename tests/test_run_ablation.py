"""批量评测、隔离、续跑及引用口径的离线回归。"""
import csv
import json
from types import SimpleNamespace

import pytest

from scripts import run_ablation
from src.config import Config
from src.run_eval import evaluate_item, is_correct


def test_numbers_have_boundaries():
    assert is_correct({"expect_keywords": ["18|十八"]}, "18°C")
    assert not is_correct({"expect_keywords": ["8"]}, "18°C")
    assert not is_correct({"expect_keywords": ["8"]}, "2.8")
    assert not is_correct({"expect_keywords": ["6.21"]}, "6.214")
    assert not is_correct({"expect_keywords": []}, "任意")


@pytest.mark.parametrize("sources,invalid,expected", [
    ([], [], False), ([{"source_id": "S1"}], [], True), ([{"source_id": "S1"}], ["S9"], False)
])
def test_keyword_score_is_separate_from_citation(sources, invalid, expected):
    item = {"id": "D01", "question": "提交什么", "expect_keywords": ["链接"], "require_source": True}
    result = SimpleNamespace(answer="链接", sources=sources, invalid_citations=invalid,
                             run_id="test", success=True, steps=1, retrieval_count=1,
                             termination_reason="finished", prompt_tokens=12, completion_tokens=7,
                             latency_ms=2)
    row = evaluate_item(SimpleNamespace(run=lambda *args, **kwargs: result), item)
    assert row["correct"] is True
    assert row["strict_correct"] is expected
    assert row["citation_ok"] is expected


def test_matrix_resume_and_review_isolation(tmp_path, monkeypatch, index_dir):
    config = Config(backend="mock", index_dir=str(index_dir), api_key="test-private")
    monkeypatch.setattr(run_ablation, "load_config", lambda: config)
    root = tmp_path / "results"
    args = ["--mock", "--results-dir", str(root), "--limit", "5", "--workers", "2"]
    assert run_ablation.main(args) == 0
    assert "test-private" not in (root / "manifest.json").read_text(encoding="utf-8")
    for name, (steps, few_shot, retrieval) in run_ablation.GROUPS.items():
        with (root / name / "metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 5
        for row in rows:
            path = root / "traces" / name / (row["run_id"] + ".jsonl")
            first = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
            assert first["max_steps"] == steps
            assert ("search_docs" in first["tools"]) == retrieval
        assert few_shot == (name != "A4")
    sample = root / "A1" / "review_sample.csv"
    sample.write_text("已复核", encoding="utf-8")
    with pytest.raises(SystemExit):
        run_ablation.main(args)
    with pytest.raises(SystemExit):
        run_ablation.main([*args, "--resume", "--seed", "77"])
    run_ablation.main([*args, "--resume"])
    assert sample.read_text(encoding="utf-8") == "已复核"
    assert len(list((root / "traces").glob("*/*.jsonl"))) == 25


def test_incomplete_run_does_not_cache_api_error(tmp_path, monkeypatch, index_dir):
    config = Config(index_dir=str(index_dir), trace_dir=str(tmp_path))
    monkeypatch.setattr(run_ablation, "evaluate_item",
                        lambda agent, item: {"termination_reason": "llm_error", "run_id": "api-error"})
    with pytest.raises(RuntimeError, match="api-error"):
        run_ablation.run_group("A1", tmp_path, config, [{"id": "x"}], 1, 0)
    assert not list((tmp_path / "records").glob("*"))
