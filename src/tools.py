"""工具层：注册、Schema 校验、执行与异常隔离。

设计取舍：
1. 文档检索工具（search_docs / read_context）是主功能，计算与换算用于验证
   多步组合，weather_mock 保留为离线演示项——没有网络依赖，评测才可复现。
2. 参数校验优先用 jsonschema，未安装时降级为 required 字段检查，
   保证框架在最小依赖环境下也能跑通。
3. 工具执行异常统一转成 ToolResult.ok=False，由循环回灌给模型，
   不向上抛异常打断整个 Agent。
4. 工具可以返回 ToolOutput（data + meta），meta 用于写轨迹；
   返回普通字符串时按无 meta 处理，保持向后兼容。
"""
from __future__ import annotations

import ast
import json
import operator
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Callable

try:  # jsonschema 为可选依赖
    import jsonschema

    _HAS_JSONSCHEMA = True
except ImportError:  # pragma: no cover - 最小依赖环境下的降级路径
    _HAS_JSONSCHEMA = False

TOOL_TIMEOUT_SECONDS = 10
MAX_CONTEXT_ITEMS = 7


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict
    handler: Callable[..., Any]


@dataclass
class ToolOutput:
    """工具的结构化返回：data 给模型读，meta 写轨迹用。"""

    data: str
    meta: dict = field(default_factory=dict)


@dataclass
class ToolResult:
    ok: bool
    data: str = ""
    error: str = ""
    latency_ms: int = 0
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 计算器
# --------------------------------------------------------------------------- #
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node: ast.AST) -> float:
    """只放行数字与四则运算，禁止任何函数调用或属性访问。"""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("表达式只允许数字")
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("不支持的表达式结构")


def calculator(expression: str) -> str:
    value = _eval_node(ast.parse(str(expression), mode="eval").body)
    return f"{value:g}"


# --------------------------------------------------------------------------- #
# 演示工具：离线固定数据，仅用于验证多步调用
# --------------------------------------------------------------------------- #
_WEATHER = {
    "南京": "18C 晴",
    "北京": "9C 多云",
    "上海": "16C 阴",
    "广州": "26C 小雨",
}


def weather_mock(city: str) -> str:
    key = str(city).strip().lower()
    for name, report in _WEATHER.items():
        if name.lower() in key or key in name.lower():
            return f"{city}当前天气：{report}"
    raise ValueError(f"没有 {city} 的天气数据，可用城市：南京、北京、上海、广州")


def unit_convert(value: float, from_unit: str, to_unit: str) -> str:
    f, t = str(from_unit).strip().upper(), str(to_unit).strip().upper()
    v = float(value)
    if f == "C" and t == "F":
        return f"{v * 9 / 5 + 32:g}F"
    if f == "F" and t == "C":
        return f"{(v - 32) * 5 / 9:g}C"
    if f == "KM" and t == "MI":
        return f"{v * 0.621371:g}MI"
    if f == "MI" and t == "KM":
        return f"{v / 0.621371:g}KM"
    raise ValueError(f"不支持的换算：{from_unit} -> {to_unit}")


# --------------------------------------------------------------------------- #
# 文档检索工具
# --------------------------------------------------------------------------- #
INDEX_HINT = "python -m src.build_index --input data/docs --output data/index"


def _require_index(index) -> None:
    if index is None:
        raise RuntimeError(
            "文档索引尚未建立，search_docs 与 read_context 不可用。"
            f"请先运行 {INDEX_HINT}，或直接说明资料不可用。"
        )
    if len(index) == 0:
        raise RuntimeError("文档索引为空，请放入文档后重新建立索引。")


def make_search_docs(index, citation, default_top_k: int = 5, max_top_k: int = 10):
    def search_docs(query: str, top_k: int = 0) -> ToolOutput:
        _require_index(index)
        try:
            limit = int(top_k) if top_k else default_top_k
        except (TypeError, ValueError):
            limit = default_top_k
        limit = max(1, min(limit, max_top_k))

        hits = index.search(query, top_k=limit)
        payload: dict = {
            "ok": True,
            "query": query,
            "query_terms": index.matched_terms(query),
            "results": [],
        }
        if not hits:
            payload["message"] = (
                "未检索到相关片段。可换用更具体的关键词再检索一次；"
                "如果仍无结果，应说明资料中没有相关内容，不要凭空补全。"
            )
            return ToolOutput(json.dumps(payload, ensure_ascii=False), meta={"hits": 0, "source_ids": []})

        for hit in hits:
            hit.source_id = citation.issue(hit.chunk)
            payload["results"].append(
                {
                    "source_id": hit.source_id,
                    "chunk_id": hit.chunk.chunk_id,
                    "document": hit.chunk.document,
                    "section": hit.chunk.section,
                    "page": hit.chunk.page,
                    "score": round(hit.score, 4),
                    "text": hit.chunk.text,
                }
            )
        payload["message"] = (
            "引用某条片段时在答案中标注其 source_id，例如 [S1]。"
            "分数仅表示词面匹配强度，不能当作答案正确率。"
        )
        meta = {
            "hits": len(hits),
            "source_ids": [item["source_id"] for item in payload["results"]],
            "chunk_ids": [item["chunk_id"] for item in payload["results"]],
        }
        return ToolOutput(json.dumps(payload, ensure_ascii=False), meta=meta)

    return search_docs


def make_read_context(index, citation, default_window: int = 1):
    def read_context(chunk_id: str, window: int = 0) -> ToolOutput:
        _require_index(index)
        try:
            span = int(window) if window else default_window
        except (TypeError, ValueError):
            span = default_window
        span = max(0, min(span, 3))

        try:
            neighbours = index.read_context(chunk_id, window=span)
        except KeyError as exc:
            raise ValueError(str(exc.args[0])) from exc

        items, used, total = [], 0, 0
        truncated = False
        for chunk in neighbours[:MAX_CONTEXT_ITEMS]:
            source_id = citation.issue(chunk)
            total += len(chunk.text)
            if used and total > 2400:
                truncated = True
                break
            used += len(chunk.text)
            items.append(
                {
                    "source_id": source_id,
                    "chunk_id": chunk.chunk_id,
                    "document": chunk.document,
                    "section": chunk.section,
                    "page": chunk.page,
                    "text": chunk.text,
                }
            )
        payload = {
            "ok": True,
            "chunk_id": chunk_id,
            "window": span,
            "truncated": truncated,
            "chunks": items,
        }
        meta = {"chunk_ids": [item["chunk_id"] for item in items],
                "source_ids": [item["source_id"] for item in items]}
        return ToolOutput(json.dumps(payload, ensure_ascii=False), meta=meta)

    return read_context


# --------------------------------------------------------------------------- #
# 注册表
# --------------------------------------------------------------------------- #
def build_default_registry(
    retriever=None,
    citation=None,
    *,
    top_k: int = 5,
    max_top_k: int = 10,
    context_window: int = 1,
    include_demo_tools: bool = True,
    enable_retrieval: bool = True,
) -> "ToolRegistry":
    """组装默认工具集。retriever 为 None 时检索工具仍注册，但调用会明确报错。"""
    if citation is None:  # 独立使用注册表（如单测）时自建一个，避免调用方到处判空
        from .rag.citation import CitationRegistry

        citation = CitationRegistry()

    registry = ToolRegistry()

    registry.register(
        ToolSpec(
            name="search_docs",
            description=(
                "在本地文档知识库中按关键词检索片段。凡是与资料内容有关的问题都应先调用它。"
                "返回片段文本、所属文档与 chunk_id，引用时使用返回的 source_id。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或短句，不要粘贴整段问题"},
                    "top_k": {"type": "integer", "description": "返回片段数，默认 5，上限 10"},
                },
                "required": ["query"],
            },
            handler=make_search_docs(retriever, citation, top_k, max_top_k),
        )
    )
    registry.register(
        ToolSpec(
            name="read_context",
            description=(
                "读取指定片段在同文档中的相邻片段，用于补足被分块截断的上下文。"
                "参数 chunk_id 必须来自 search_docs 的返回结果。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string", "description": "片段编号，如 doc01-c003"},
                    "window": {"type": "integer", "description": "前后各读取几个片段，默认 1，上限 3"},
                },
                "required": ["chunk_id"],
            },
            handler=make_read_context(retriever, citation, context_window),
        )
    )
    registry.register(
        ToolSpec(
            name="calculator",
            description="计算数学表达式，支持 + - * / ** % 与括号。用于确定性算术。",
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "数学表达式，如 (18-32)*5/9"}},
                "required": ["expression"],
            },
            handler=calculator,
        )
    )
    registry.register(
        ToolSpec(
            name="unit_convert",
            description="单位换算，支持温度 C/F 与距离 KM/MI。",
            parameters={
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "待换算数值"},
                    "from_unit": {"type": "string", "description": "源单位，如 C"},
                    "to_unit": {"type": "string", "description": "目标单位，如 F"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
            handler=unit_convert,
        )
    )
    if include_demo_tools:
        registry.register(
            ToolSpec(
                name="weather_mock",
                description="演示工具：查询内置城市天气（离线固定数据）。仅支持南京、北京、上海、广州。",
                parameters={
                    "type": "object",
                    "properties": {"city": {"type": "string", "description": "城市名，如 南京"}},
                    "required": ["city"],
                },
                handler=weather_mock,
            )
        )
    if not enable_retrieval:
        # 消融 A5：只摘检索工具，其余工具与注册顺序不变，保证对比组之间差异只有一处
        registry.remove("search_docs")
        registry.remove("read_context")
    return registry


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._pool = ThreadPoolExecutor(max_workers=4)

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"工具重复注册：{spec.name}")
        self._tools[spec.name] = spec

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def remove(self, name: str) -> None:
        """摘除已注册工具。用于消融实验：注册顺序保持单一，只在最后按开关摘。"""
        self._tools.pop(name, None)
    def describe(self) -> str:
        """由 Schema 自动生成工具清单，避免手写描述与代码不一致。"""
        lines = []
        for spec in self._tools.values():
            params = ", ".join(
                f"{k}({v.get('type', 'any')})" for k, v in spec.parameters.get("properties", {}).items()
            )
            lines.append(f"- {spec.name}: {spec.description} 参数：{params or '无'}")
        return "\n".join(lines)

    def validate(self, spec: ToolSpec, args: dict) -> str | None:
        if _HAS_JSONSCHEMA:
            try:
                jsonschema.validate(args, spec.parameters)
                return None
            except jsonschema.ValidationError as exc:
                return f"参数校验失败：{exc.message}"
        for key in spec.parameters.get("required", []):
            if key not in args:
                return f"参数校验失败：缺少必填参数 {key}"
        return None

    def execute(self, name: str, args: dict | None = None) -> ToolResult:
        started = time.perf_counter()
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(
                ok=False,
                error=f"工具不存在：{name}。可用工具：{', '.join(self.names)}",
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        args = args or {}
        if not isinstance(args, dict):
            return ToolResult(ok=False, error="action_input 必须是 JSON 对象")

        error = self.validate(spec, args)
        if error:
            return ToolResult(ok=False, error=error, latency_ms=int((time.perf_counter() - started) * 1000))

        future = self._pool.submit(spec.handler, **args)
        try:
            raw = future.result(timeout=TOOL_TIMEOUT_SECONDS)
        except FutureTimeout:
            return ToolResult(
                ok=False,
                error=f"工具执行超时（>{TOOL_TIMEOUT_SECONDS}s）",
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        except TypeError as exc:
            return ToolResult(
                ok=False, error=f"参数不匹配：{exc}", latency_ms=int((time.perf_counter() - started) * 1000)
            )
        except Exception as exc:  # noqa: BLE001 - 工具异常一律隔离，回灌给模型
            return ToolResult(
                ok=False, error=f"{type(exc).__name__}: {exc}",
                latency_ms=int((time.perf_counter() - started) * 1000),
            )

        data, meta = (raw.data, raw.meta) if isinstance(raw, ToolOutput) else (str(raw), {})
        return ToolResult(
            ok=True, data=data, meta=meta, latency_ms=int((time.perf_counter() - started) * 1000)
        )
