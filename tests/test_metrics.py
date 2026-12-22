"""指标口径单测（成员 A）。

重点覆盖「预期失败题不进可答题分母」：题集里 X01–X03 的设计意图就是失败，
它们的 expect_keywords 是正确拒答里不会出现的词，混进分母会压低准确率上限。
"""
from src.metrics import EXPECT_FAIL_CATEGORIES, summarize, to_markdown


def _record(**kwargs) -> dict:
    base = {
        "id": "Q",
        "category": "doc_single",
        "correct": False,
        "success": True,
        "steps": 1,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "latency_ms": 100,
        "require_source": False,
        "citation_ok": True,
        "invalid_citations": "",
        "source_count": 0,
        "termination_reason": "finished",
    }
    base.update(kwargs)
    return base


def test_expect_fail_categories_are_declared():
    assert {"unsupported", "out_of_scope", "param_trap"} == EXPECT_FAIL_CATEGORIES


def test_expected_failures_excluded_from_answerable_accuracy():
    records = [
        _record(id="D01", correct=True),
        _record(id="D02", correct=False),
        _record(id="X01", category="unsupported", correct=False),
        _record(id="X02", category="out_of_scope", correct=False),
    ]
    summary = summarize(records)

    assert summary["total"] == 4
    assert summary["accuracy"] == 0.25
    assert summary["answerable_total"] == 2
    assert summary["answerable_correct"] == 1
    assert summary["accuracy_answerable"] == 0.5
    assert summary["expect_fail_total"] == 2


def test_answerable_accuracy_is_none_without_answerable_items():
    summary = summarize([_record(category="param_trap")])
    assert summary["answerable_total"] == 0
    assert summary["accuracy_answerable"] is None


def test_markdown_reports_both_accuracy_scopes():
    markdown = to_markdown(summarize([_record(correct=True)]))
    assert "准确率（全部题）" in markdown
    assert "可答题" in markdown
    assert "预期失败题" in markdown


def test_empty_records_returns_zero_total():
    assert summarize([]) == {"total": 0}
