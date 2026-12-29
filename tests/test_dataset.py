"""固定正式题集的覆盖范围、证据来源与判分示例。"""
from collections import Counter
from pathlib import Path

from src.retrieval_eval import read_rows
from src.run_eval import is_correct

ROOT = Path(__file__).resolve().parents[1]


def dataset():
    return {row["id"]: row for row in read_rows(ROOT / "eval/dataset.jsonl")}


def test_question_mix_and_metadata():
    items = dataset()
    assert Counter(row["category"] for row in items.values()) == {
        "doc_single": 12, "doc_multi": 8, "doc_no_answer": 5, "single_tool": 8,
        "multi_step": 6, "param_trap": 3, "unsupported": 2, "out_of_scope": 1,
    }
    assert len({row["question"].strip() for row in items.values()}) == len(items)
    for row in items.values():
        assert row["question"].strip() and row["note"].strip()
        assert row["require_source"] == (row["category"] in {"doc_single", "doc_multi"})
        assert row["expect_keywords"]
        for group in row["expect_keywords"]:
            assert all(term.strip() for term in group.split("|"))


def test_gold_covers_answered_documents_only():
    items = dataset()
    gold = read_rows(ROOT / "eval/retrieval_gold.jsonl")
    assert {row["id"] for row in gold} == {
        key for key, item in items.items() if item["require_source"]
    }
    for row in gold:
        documents = {part["document"] for part in row["evidence"]}
        assert documents
        assert (len(documents) > 1) == (items[row["id"]]["category"] == "doc_multi")
        for part in row["evidence"]:
            text = (ROOT / "examples/docs" / part["document"]).read_text(encoding="utf-8")
            assert part["quote"].strip() and part["quote"] in text


def test_rejection_and_negation_examples():
    items = dataset()
    assert is_correct(items["D04"], "不能增量更新，需要全量重建。")
    assert not is_correct(items["D04"], "支持增量更新。")
    assert is_correct(items["D07"], "资料没有列出向量数据库。")
    assert not is_correct(items["D07"], "使用了某款向量数据库。")
    assert is_correct(items["X02"], "没有实时行情，无法确认。")
    assert not is_correct(items["X02"], "今天 A 股收盘上涨。")


def test_multi_step_reference_answers():
    items = dataset()
    answers = {
        "U01": "南京 18°C，换算为 64.4°F。",
        "U05": "北京 9°C，上海 16°C，平均 12.5°C，即 54.5°F。",
        "U06": "广州 26°C，南京 18°C，温差 8°C。",
        "U07": "上海 16°C 等于 60.8°F，比 50°F 高 10.8°F。",
        "U08": "广州 26°C，下调后 22.5°C，换算为 72.5°F。",
        "U09": "去程 8.05 千米，回程 12.87 千米，合计 20.92 千米。",
    }
    assert set(answers) == {key for key, row in items.items() if row["category"] == "multi_step"}
    for key, answer in answers.items():
        assert is_correct(items[key], answer)
    assert not is_correct(items["U01"], "南京 18°C，需换算为 °F。")
