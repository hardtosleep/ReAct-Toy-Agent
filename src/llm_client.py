"""LLM 客户端：可插拔后端 + 重试 + token 统计。

设计取舍：
1. openai 包延迟导入。LLM_BACKEND=mock 时完全不依赖第三方包，
   组员 clone 下来不装任何东西也能跑通 demo 与单测。
2. 真实后端统一走 OpenAI 兼容格式，DeepSeek / Qwen / GLM 只改 .env 三项。
3. 网络重试不计入 Agent 步数，避免把网络抖动误判为推理失败。
4. 错误分级（成员 C 补充）：401/403（key 错）、400/404/422（模型名或参数错）重试没有意义，
   直接失败并给出可执行提示；429/5xx/超时/连接异常按指数退避重试。
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from .config import Config

MOCK_BACKEND = "mock"

# 重试也不会变好的状态码：鉴权、模型名、参数错误
FAIL_FAST_STATUS = {400, 401, 403, 404, 422}


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class LLMStats:
    """累计调用统计，供评测与成本核算直接取用。"""

    calls: int = 0
    retries: int = 0
    failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "retries": self.retries,
            "failures": self.failures,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": self.latency_ms,
        }


def _accumulate(stats: LLMStats, response: LLMResponse) -> None:
    stats.calls += 1
    stats.prompt_tokens += response.prompt_tokens
    stats.completion_tokens += response.completion_tokens
    stats.latency_ms += response.latency_ms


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


# 触发文档检索的问题线索。仅用于 mock 后端模拟「先查资料」的行为，
# 真实模型由 prompts/system_react.md 的规则约束，不依赖这张词表。
DOC_HINTS = (
    "资料", "文档", "知识库", "提交", "要求", "格式", "索引", "检索",
    "项目", "规范", "来源", "ReAct", "Agent", "是什么", "介绍",
    "工具", "哪些", "哪几", "条件", "作用", "支持", "更新", "含义", "怎么用",
)

# mock 专用：模拟「资料不足时如实说明」。真实模型是否肯认输由评测观察，不靠关键词。
NO_ANSWER_HINTS = ("向量", "embedding", "OCR", "GPU", "微调")


def _doc_answer(question: str, observation: str) -> dict:
    """把 search_docs / read_context 的返回整理成带来源标记的答案。"""
    if any(k in question for k in NO_ANSWER_HINTS):
        return {"thought": "检索到的内容无法支撑这个问题。",
                "final_answer": "资料中未找到相关内容，建议补充文档或更换关键词。"}

    payload = None
    try:
        payload = json.loads(observation)
    except (json.JSONDecodeError, TypeError):
        payload = None

    items = []
    if isinstance(payload, dict):
        items = payload.get("results") or payload.get("chunks") or []

    if not items:
        return {"thought": "检索没有命中片段，不能凭空补全资料内容。",
                "final_answer": "资料中未找到相关内容，建议补充文档或更换关键词。"}

    texts, ids = [], []
    for item in items[:3]:
        text = str(item.get("text", "")).replace("\n", " ").strip()
        if len(text) > 120:
            text = text[:120] + "…"
        if text:
            texts.append(text)
        source_id = item.get("source_id")
        if source_id:
            ids.append(source_id)

    answer = "根据资料：" + "；".join(texts)
    if ids:
        answer += " " + "".join(f"[{sid}]" for sid in ids)
    return {"thought": "检索到相关片段，据此作答并标注来源。", "final_answer": answer}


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

    if any(k in question for k in DOC_HINTS):
        if steps == 0:
            return dump({"thought": "这是资料性问题，先检索本地文档。", "action": "search_docs",
                         "action_input": {"query": question, "top_k": 3}})
        return dump(_doc_answer(question, observation))

    # 兜底：不做任何工具调用直接作答，刻意复现「过早收敛」失败模式
    return dump({"thought": "这个问题我可以直接回答。",
                 "final_answer": f"关于「{question}」，我只能给出概略说明。"})


class MockLLMClient:
    def __init__(self) -> None:
        self.stats = LLMStats()

    def chat(self, messages: list[dict]) -> LLMResponse:
        started = time.perf_counter()
        text = _mock_reply(messages)
        response = LLMResponse(
            text=text,
            prompt_tokens=len(json.dumps(messages, ensure_ascii=False)) // 4,
            completion_tokens=len(text) // 4,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
        _accumulate(self.stats, response)
        return response


# --------------------------------------------------------------------------- #
# 真实后端
# --------------------------------------------------------------------------- #
def _status_code(exc: BaseException | None) -> int | None:
    """从异常里取 HTTP 状态码，兼容 openai SDK 与标准库异常。"""
    if exc is None:
        return None
    for attr in ("status_code", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


def _error_hint(exc: BaseException | None) -> str:
    """把常见失败翻译成可执行提示，避免只抛一个裸异常。"""
    status = _status_code(exc)
    text = str(exc or "").lower()
    if status in (401, 403):
        return f"鉴权失败（HTTP {status}）：请检查 .env 中的 LLM_API_KEY 是否正确、是否过期"
    if status == 404:
        return "接口或模型不存在（HTTP 404）：请检查 LLM_BASE_URL 与 LLM_MODEL"
    if status == 429:
        return "触发限流（HTTP 429）：已按指数退避重试，失败后可降低并发或稍后再跑"
    if status is not None and status >= 500:
        return f"模型服务内部错误（HTTP {status}）"
    if isinstance(exc, TimeoutError) or "timeout" in text or "timed out" in text:
        return "请求超时：可调大 .env 中的 REQUEST_TIMEOUT"
    if "connection" in text or "connect" in text:
        return "连接失败：请检查网络与 LLM_BASE_URL"
    return ""


def _is_format_rejection(exc: BaseException) -> bool:
    """部分兼容服务不支持 response_format=json_object，只有这类错误才值得降级重试。"""
    status = _status_code(exc)
    text = str(exc).lower()
    if "response_format" in text or "json_object" in text:
        return True
    return status in {400, 422, 501}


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
        self.stats = LLMStats()

    def _call(self, messages: list[dict], force_json: bool) -> Any:
        kwargs: dict[str, Any] = {
            "model": self._cfg.model,
            "messages": messages,
            "temperature": self._cfg.temperature,
        }
        if self._cfg.max_tokens > 0:
            kwargs["max_tokens"] = self._cfg.max_tokens
        if force_json:
            kwargs["response_format"] = {"type": "json_object"}
        return self._client.chat.completions.create(**kwargs)

    def chat(self, messages: list[dict]) -> LLMResponse:
        started = time.perf_counter()
        last_error: Exception | None = None
        attempts = 0

        for attempt in range(self._cfg.max_retries + 1):
            attempts += 1
            try:
                try:
                    resp = self._call(messages, force_json=True)
                except Exception as exc:  # noqa: BLE001
                    if not _is_format_rejection(exc):
                        raise
                    # 服务不支持 response_format 时退回普通调用
                    resp = self._call(messages, force_json=False)

                text = (resp.choices[0].message.content or "").strip()
                if not text:
                    raise RuntimeError("模型返回空内容（可能被安全策略拦截或达到长度上限）")

                usage = getattr(resp, "usage", None)
                response = LLMResponse(
                    text=text,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )
                _accumulate(self.stats, response)
                return response

            except Exception as exc:  # noqa: BLE001 - 网络/限流统一在这里分级
                last_error = exc
                if _status_code(exc) in FAIL_FAST_STATUS:
                    break
                if attempt < self._cfg.max_retries:
                    self.stats.retries += 1
                    time.sleep(min(2 ** attempt, 8))

        self.stats.failures += 1
        hint = _error_hint(last_error)
        detail = f"：{hint}" if hint else ""
        raise RuntimeError(
            f"LLM 调用失败{detail}（已尝试 {attempts} 次）：{last_error}"
        ) from last_error

    def reset_stats(self) -> None:
        self.stats = LLMStats()


def build_client(cfg: Config) -> MockLLMClient | OpenAICompatClient:
    if cfg.backend == MOCK_BACKEND:
        return MockLLMClient()
    if cfg.backend == "openai":
        return OpenAICompatClient(cfg)
    raise ValueError(f"未知的 LLM_BACKEND：{cfg.backend}（可选 mock / openai）")
