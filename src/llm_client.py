"""LLM 客户端：可插拔后端 + 重试 + token 统计。

设计取舍：
1. openai 包延迟导入。LLM_BACKEND=mock 时完全不依赖第三方包，
   组员 clone 下来不装任何东西也能跑通 demo 与单测。
2. 真实后端统一走 OpenAI 兼容格式，DeepSeek / Qwen / GLM 只改 .env 三项。
3. 网络重试不计入 Agent 步数，避免把网络抖动误判为推理失败。
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from .config import Config

MOCK_BACKEND = "mock"


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


# --------------------------------------------------------------------------- #
# Mock 后端：仅用于离线跑通框架、单测与演示，不参与真实评测结论
# --------------------------------------------------------------------------- #
_KNOWN_CITIES = ("南京", "北京", "上海", "广州")


def _extract(messages: list[dict], pattern: str) -> str:
    """取最后一个匹配：few-shot 示例里也有同名标记，真实输入总在最后。"""
    text = "\n".join(str(m.get("content", "")) for m in messages)
    found = re.findall(pattern, text)
    return found[-1].strip() if found else ""


def _last_observation(messages: list[dict]) -> str:
    text = "\n".join(str(m.get("content", "")) for m in messages)
    found = re.findall(r"observation:\s*(.+)", text)
    return found[-1].strip() if found else ""


def _mock_reply(messages: list[dict]) -> str:
    """按关键词返回结构化决策，让离线 demo 能完整走完 ReAct 循环。"""
    question = _extract(messages, r"【问题】\s*(.+)")
    step_raw = _extract(messages, r"【已执行步骤】\s*(\d+)")
    steps = int(step_raw) if step_raw.isdigit() else 0
    observation = _last_observation(messages)

    def dump(payload: dict) -> str:
        return json.dumps(payload, ensure_ascii=False)

    # 换算题优先于纯天气题：题目同时含「天气」和「华氏」时，目标是换算
    if "华氏" in question or "摄氏" in question:
        match = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:度|℃|C)", question)
        value = float(match.group(1)) if match else 18.0
        if re.search(r"-?\d+(?:\.\d+)?\s*F", observation):
            return dump({"thought": "已经拿到换算结果。", "final_answer": f"结果是 {observation}"})
        if steps == 0:
            if "天气" in question or not match:
                city = next((c for c in _KNOWN_CITIES if c in question), "南京")
                return dump({"thought": "先查气温，再换算。", "action": "weather_mock",
                             "action_input": {"city": city}})
            return dump({"thought": "直接做温度换算。", "action": "unit_convert",
                         "action_input": {"value": value, "from_unit": "C", "to_unit": "F"}})
        numbers = re.findall(r"(-?\d+(?:\.\d+)?)\s*C", observation)
        celsius = float(numbers[0]) if numbers else value
        return dump({"thought": "把摄氏温度换算成华氏。", "action": "unit_convert",
                     "action_input": {"value": celsius, "from_unit": "C", "to_unit": "F"}})

    if "天气" in question or "气温" in question:
        city = next((c for c in _KNOWN_CITIES if c in question), "南京")
        if steps == 0:
            return dump({"thought": "需要先调用天气工具获取实况。", "action": "weather_mock",
                         "action_input": {"city": city}})
        return dump({"thought": "已拿到天气实况，可以直接回答。",
                     "final_answer": f"查询结果：{observation}"})

    if re.search(r"(\d+\s*[\+\-\*/]\s*\d+)|计算|等于多少", question):
        expr = re.search(r"[\d\.\s\+\-\*/\(\)]{3,}", question)
        expression = expr.group(0).strip() if expr else "1+1"
        if steps == 0:
            return dump({"thought": "这是确定性算术，调用计算器。", "action": "calculator",
                         "action_input": {"expression": expression}})
        return dump({"thought": "拿到计算结果。", "final_answer": f"结果是 {observation}"})

    if any(k in question for k in ("ReAct", "Agent", "工具调用", "是什么", "介绍")):
        if steps == 0:
            return dump({"thought": "先检索本地知识库。", "action": "search_mock",
                         "action_input": {"query": question[:20]}})
        return dump({"thought": "检索到背景资料，可以回答。", "final_answer": observation})

    # 兜底：不做任何工具调用直接作答，刻意复现「过早收敛」失败模式
    return dump({"thought": "这个问题我可以直接回答。",
                 "final_answer": f"关于「{question}」，我只能给出概略说明。"})


class MockLLMClient:
    def chat(self, messages: list[dict]) -> LLMResponse:
        started = time.perf_counter()
        text = _mock_reply(messages)
        return LLMResponse(
            text=text,
            prompt_tokens=len(json.dumps(messages, ensure_ascii=False)) // 4,
            completion_tokens=len(text) // 4,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )


# --------------------------------------------------------------------------- #
# 真实后端
# --------------------------------------------------------------------------- #
class OpenAICompatClient:
    def __init__(self, cfg: Config) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "缺少 openai 包。请执行 pip install -r requirements.txt，"
                "或设置 LLM_BACKEND=mock 使用离线后端。"
            ) from exc
        self._cfg = cfg
        self._client = OpenAI(
            base_url=cfg.base_url, api_key=cfg.api_key, timeout=cfg.request_timeout
        )

    def _call(self, messages: list[dict], force_json: bool) -> Any:
        kwargs: dict[str, Any] = {
            "model": self._cfg.model,
            "messages": messages,
            "temperature": self._cfg.temperature,
        }
        if force_json:
            kwargs["response_format"] = {"type": "json_object"}
        return self._client.chat.completions.create(**kwargs)

    def chat(self, messages: list[dict]) -> LLMResponse:
        started = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(self._cfg.max_retries + 1):
            try:
                try:
                    resp = self._call(messages, force_json=True)
                except Exception:
                    # 部分兼容服务不支持 response_format，退回普通调用
                    resp = self._call(messages, force_json=False)
                usage = getattr(resp, "usage", None)
                return LLMResponse(
                    text=resp.choices[0].message.content or "",
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )
            except Exception as exc:  # noqa: BLE001 - 网络/限流统一重试
                last_error = exc
                if attempt < self._cfg.max_retries:
                    time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"LLM 调用失败（已重试 {self._cfg.max_retries} 次）：{last_error}")


def build_client(cfg: Config) -> MockLLMClient | OpenAICompatClient:
    if cfg.backend == MOCK_BACKEND:
        return MockLLMClient()
    if cfg.backend == "openai":
        return OpenAICompatClient(cfg)
    raise ValueError(f"未知的 LLM_BACKEND：{cfg.backend}（可选 mock / openai）")
