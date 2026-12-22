"""内置确定性工具：计算器、单位换算、离线演示天气。

从 `src/tools.py` 拆出，原因只有一个：设计文档 NFR-04 要求核心模块单文件不超过
400 行，工具层拆成「注册与执行机制」（tools.py）和「具体工具实现」（本文件）后，
两边都留出了增补空间。这些工具不依赖检索层，也不访问网络，评测在任何环境可复现。
"""
from __future__ import annotations

import ast
import operator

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
