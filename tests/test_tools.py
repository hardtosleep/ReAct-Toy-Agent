"""工具层单测：注册、校验、执行、异常隔离、检索与上下文读取。"""
import json

import pytest

from src.rag.citation import CitationRegistry
from src.tools import build_default_registry


@pytest.fixture()
def registry():
    return build_default_registry()


@pytest.fixture()
def rag_registry(doc_index):
    citation = CitationRegistry()
    return build_default_registry(retriever=doc_index, citation=citation), citation


def test_default_tools_registered(registry):
    assert set(registry.names) == {
        "calculator",
        "weather_mock",
        "search_docs",
        "read_context",
        "unit_convert",
    }


def test_demo_tool_can_be_disabled():
    names = build_default_registry(include_demo_tools=False).names
    assert "weather_mock" not in names
    assert "search_docs" in names


def test_calculator_basic(registry):
    result = registry.execute("calculator", {"expression": "(3+4)*5"})
    assert result.ok and result.data == "35"


def test_calculator_rejects_code_injection(registry):
    result = registry.execute("calculator", {"expression": "__import__('os').system('ls')"})
    assert not result.ok
    assert "不支持的表达式结构" in result.error


def test_unknown_tool_returns_error(registry):
    result = registry.execute("no_such_tool", {})
    assert not result.ok
    assert "工具不存在" in result.error


def test_missing_required_argument(registry):
    result = registry.execute("weather_mock", {})
    assert not result.ok
    assert "参数" in result.error


def test_weather_supported_city(registry):
    result = registry.execute("weather_mock", {"city": "南京"})
    assert result.ok and "18" in result.data


def test_weather_unsupported_city(registry):
    result = registry.execute("weather_mock", {"city": "拉萨"})
    assert not result.ok and "没有" in result.error


def test_unit_convert_temperature(registry):
    assert registry.execute("unit_convert", {"value": 100, "from_unit": "C", "to_unit": "F"}).data == "212F"
    assert registry.execute("unit_convert", {"value": 212, "from_unit": "F", "to_unit": "C"}).data == "100C"


def test_describe_contains_schema(registry):
    text = registry.describe()
    assert "calculator" in text and "expression" in text
    assert "search_docs" in text and "chunk_id" in text


# --------------------------------------------------------------------------- #
# 检索工具
# --------------------------------------------------------------------------- #
def test_search_docs_without_index_gives_actionable_error(registry):
    result = registry.execute("search_docs", {"query": "提交要求"})
    assert not result.ok
    assert "索引" in result.error and "build_index" in result.error


def test_search_docs_returns_sources(rag_registry):
    registry, citation = rag_registry
    result = registry.execute("search_docs", {"query": "组员名单"})
    assert result.ok
    payload = json.loads(result.data)
    assert payload["results"]
    top = payload["results"][0]
    assert top["source_id"].startswith("S")
    assert top["chunk_id"] and top["document"].endswith(".md")
    assert top["source_id"] in citation.issued
    assert result.meta["hits"] == len(payload["results"])


def test_search_docs_empty_hit_is_not_fabricated(rag_registry):
    registry, _ = rag_registry
    result = registry.execute("search_docs", {"query": "量子纠缠拓扑绝缘体"})
    assert result.ok
    payload = json.loads(result.data)
    assert payload["results"] == []
    assert "未检索到" in payload["message"]


def test_search_docs_clamps_top_k(rag_registry):
    registry, _ = rag_registry
    payload = json.loads(registry.execute("search_docs", {"query": "提交", "top_k": 999}).data)
    assert len(payload["results"]) <= 10


def test_read_context_returns_window(rag_registry):
    registry, _ = rag_registry
    first = json.loads(registry.execute("search_docs", {"query": "终止条件"}).data)
    chunk_id = first["results"][0]["chunk_id"]
    payload = json.loads(registry.execute("read_context", {"chunk_id": chunk_id, "window": 1}).data)
    assert payload["ok"] and payload["chunks"]
    assert chunk_id in [item["chunk_id"] for item in payload["chunks"]]


def test_read_context_invalid_id_reports_error(rag_registry):
    registry, _ = rag_registry
    result = registry.execute("read_context", {"chunk_id": "d99-c001"})
    assert not result.ok
    assert "不存在" in result.error


def test_search_docs_reuses_source_id(rag_registry):
    registry, citation = rag_registry
    first = json.loads(registry.execute("search_docs", {"query": "提交要求"}).data)
    second = json.loads(registry.execute("search_docs", {"query": "提交要求"}).data)
    assert first["results"][0]["source_id"] == second["results"][0]["source_id"]
    assert len(citation.issued) == len(first["results"])
