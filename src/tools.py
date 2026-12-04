"""工具层：注册、Schema 校验、执行与异常隔离。

设计取舍：
1. 工具用本地固定数据（weather_mock / search_mock），不用真实网络 API。
   评测要可复现，外部接口抖动会把「模型能力问题」和「网络问题」混在一起。
2. 参数校验优先用 jsonschema，未安装时降级为 required 字段检查，
   保证框架在零依赖环境下也能跑通。
3. 工具执行异常统一转成 ToolResult.ok=False，由循环回灌给模型，
   不向上抛异常打断整个 Agent。
"""
from __future__ import annotations

import ast
import operator
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Callable

try:  # jsonschema 为可选依赖
    import jsonschema

    _HAS_JSONSCHEMA = True
except ImportError:  # pragma: no cover - 零依赖环境下的降级路径
    _HAS_JSONSCHEMA = False

TOOL_TIMEOUT_SECONDS = 5


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict
    handler: Callable[..., Any]


@dataclass
class ToolResult:
    ok: bool
    data: str = ""
    error: str = ""
    latency_ms: int = 0


# --------------------------------------------------------------------------- #
# 内置工具实现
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


_WEATHER = {
    "南京": "18C 晴",
    "北京": "9C 多云",
    "上海": "16C 阴",
    "广州": "26C 小雨",
    "nanking": "18C 晴",
    "beijing": "9C 多云",
    "shanghai": "16C 阴",
}


def weather_mock(city: str) -> str:
    key = str(city).strip().lower()
    for name, report in _WEATHER.items():
        if name.lower() in key or key in name.lower():
            return f"{city}当前天气：{report}"
    raise ValueError(f"没有 {city} 的天气数据，可用城市：南京、北京、上海、广州")


_CORPUS = [
    ("react", "ReAct 由 Yao 等人在 2022 年提出，让模型交替产生推理痕迹与动作，并把观察结果回灌上下文。"),
    ("论文", "ReAct 论文 arXiv 编号 2210.03629，发表于 ICLR 2023。"),
    ("agent", "Agent 指能自主规划、调用工具并根据反馈调整策略的大模型应用形态。"),
    ("工具调用", "工具调用通过 JSON Schema 描述函数签名，由模型输出结构化参数，再由宿主执行。"),
]


def search_mock(query: str) -> str:
    key = str(query).strip().lower()
    hits = [text for tag, text in _CORPUS if tag.lower() in key or key in tag.lower()]
    if not hits:
        return "未检索到相关片段。"
    return "\n".join(hits[:2])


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
# 注册表
# --------------------------------------------------------------------------- #
def build_default_registry() -> "ToolRegistry":
    registry = ToolRegistry()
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
            name="weather_mock",
            description="查询城市当前天气，返回温度与天气描述。仅支持南京、北京、上海、广州。",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string", "description": "城市名，如 南京"}},
                "required": ["city"],
            },
            handler=weather_mock,
        )
    )
    registry.register(
        ToolSpec(
            name="search_mock",
            description="在本地知识库中检索概念解释，用于回答 ReAct、Agent、工具调用等背景问题。",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string", "description": "检索关键词"}},
                "required": ["query"],
            },
            handler=search_mock,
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
            data = future.result(timeout=TOOL_TIMEOUT_SECONDS)
            return ToolResult(
                ok=True, data=str(data), latency_ms=int((time.perf_counter() - started) * 1000)
            )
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
