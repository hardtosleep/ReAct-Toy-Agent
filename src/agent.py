"""Agent 核心：ReAct 循环状态机。

显式状态机而非递归，好处是每一步都能落盘、能单测、能中断后复盘。
循环只做四件事：判定是否终止 → 拼 prompt → 调模型 → 解析并执行动作。
所有策略判断（终止、工具选择、格式化）都下沉到各自模块。

本轮新增：文档检索工具与来源校验。每次运行新建一个 CitationRegistry，
检索工具从它领 [S1] 这类编号，答案生成后由循环校验编号是否真实存在，
虚构的编号单独记录，不静默放过。
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from . import termination
from .config import Config, load_config
from .llm_client import build_client
from .memory import Memory
from .prompt import build_messages
from .rag.citation import CitationRegistry
from .rag.retriever import try_load_index
from .tools import ToolRegistry, build_default_registry
from .trace import TraceWriter, new_run_id

RETRIEVAL_TOOLS = ("search_docs", "read_context")


@dataclass
class AgentStep:
    step: int
    thought: str = ""
    action: str | None = None
    action_input: dict | None = None
    observation: str | None = None
    is_final: bool = False
    error: str = ""


@dataclass
class AgentState:
    question: str
    max_steps: int = 8
    step: int = 0
    history: list[AgentStep] = field(default_factory=list)
    parse_error_count: int = 0
    consecutive_same_action: int = 0
    last_signature: tuple | None = None
    answer: str | None = None
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)


@dataclass
class AgentResult:
    question: str
    answer: str | None
    success: bool
    steps: int
    termination_reason: str
    run_id: str
    trace_path: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    error: str = ""
    sources: list[dict] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    retrieval_count: int = 0

    @property
    def has_source(self) -> bool:
        return bool(self.sources)


@dataclass
class ParsedDecision:
    ok: bool
    thought: str = ""
    action: str | None = None
    action_input: dict | None = None
    final_answer: str | None = None
    error: str = ""


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S)


def parse_structured_output(raw: str) -> ParsedDecision:
    """从模型输出中解析决策。容忍代码块包裹，但不猜测缺失字段。"""
    if not raw or not raw.strip():
        return ParsedDecision(ok=False, error="模型返回空内容")

    text = raw.strip()
    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    payload: Any = None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                payload = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                payload = None

    if not isinstance(payload, dict):
        return ParsedDecision(ok=False, error="输出不是合法 JSON 对象")

    thought = str(payload.get("thought", "")).strip()
    if "final_answer" in payload and payload["final_answer"] is not None:
        return ParsedDecision(ok=True, thought=thought, final_answer=str(payload["final_answer"]).strip())

    action = payload.get("action")
    if not action:
        return ParsedDecision(ok=False, error="缺少 action 或 final_answer 字段")
    action_input = payload.get("action_input", {})
    if action_input is None:
        action_input = {}
    if not isinstance(action_input, dict):
        return ParsedDecision(ok=False, error="action_input 必须是 JSON 对象")
    return ParsedDecision(ok=True, thought=thought, action=str(action), action_input=action_input)


class Agent:
    def __init__(
        self,
        cfg: Config | None = None,
        registry: ToolRegistry | None = None,
        llm=None,
        retriever=None,
        use_memory: bool = False,
        use_few_shot: bool = True,
    ) -> None:
        self.cfg = cfg or load_config()
        self.llm = llm or build_client(self.cfg)
        self.memory = Memory(enabled=use_memory)
        self.use_few_shot = use_few_shot
        self.citation = CitationRegistry()

        if retriever is not None:
            self.retriever, self.index_error = retriever, ""
        else:
            self.retriever, self.index_error = try_load_index(self.cfg.index_dir)

        # 消融 A5：关掉检索后既不注册检索工具，也要在 prompt 里说清知识库不可用，
        # 否则模型会凭记忆硬答，对比组失去意义
        if not self.cfg.enable_retrieval:
            self.retriever = None
            self.index_error = "检索已关闭（消融 A5：ENABLE_RETRIEVAL=0）"

        # 外部注入的注册表（单测用）优先；否则每次运行重建，以保证来源编号按次隔离
        self._external_registry = registry
        self.registry = registry or self._build_registry()

    def _build_registry(self) -> ToolRegistry:
        return build_default_registry(
            retriever=self.retriever,
            citation=self.citation,
            top_k=self.cfg.top_k,
            max_top_k=self.cfg.max_top_k,
            context_window=self.cfg.context_window,
            include_demo_tools=self.cfg.include_demo_tools,
            enable_retrieval=self.cfg.enable_retrieval,
        )

    def run(self, question: str, question_id: str = "", run_id: str | None = None) -> AgentResult:
        started = time.perf_counter()
        state = AgentState(question=question, max_steps=self.cfg.max_steps)
        run_id = run_id or new_run_id()
        prompt_tokens = completion_tokens = 0
        error = ""
        sources: list[dict] = []
        invalid_citations: list[str] = []
        retrieval_count = 0

        # 每次运行重置来源编号，避免上一题发出的 S1 泄漏到本题
        self.citation = CitationRegistry()
        if self._external_registry is None:
            self.registry = self._build_registry()
        registry = self.registry

        with TraceWriter(run_id, self.cfg.trace_dir) as trace:
            trace.write(kind="start", question_id=question_id, question=question,
                        backend=self.cfg.backend, model=self.cfg.model or "mock",
                        max_steps=self.cfg.max_steps,
                        tools=registry.names,
                        index_docs=self.retriever.doc_count if self.retriever else 0,
                        index_chunks=len(self.retriever) if self.retriever else 0,
                        index_error=self.index_error)
            stop_reason = "max_steps"

            while True:
                decision = termination.check(
                    state,
                    max_parse_errors=self.cfg.max_parse_errors,
                    max_same_action=self.cfg.max_same_action,
                )
                if decision.should_stop:
                    stop_reason = decision.reason
                    trace.write(kind="end", termination_reason=decision.reason,
                                answer=decision.answer, steps=state.step,
                                parse_error_count=state.parse_error_count,
                                sources=sources, invalid_citations=invalid_citations,
                                retrieval_count=retrieval_count)
                    break

                try:
                    messages = build_messages(state, registry, use_few_shot=self.use_few_shot,
                                              retriever=self.retriever, index_error=self.index_error)
                    response = self.llm.chat(messages)
                except Exception as exc:  # noqa: BLE001 - 调用失败也要留痕并正常退出
                    error = f"{type(exc).__name__}: {exc}"
                    stop_reason = "llm_error"
                    trace.write(kind="end", termination_reason=stop_reason, error=error)
                    state.answer = None
                    break

                prompt_tokens += response.prompt_tokens
                completion_tokens += response.completion_tokens
                parsed = parse_structured_output(response.text)

                if not parsed.ok:
                    state.parse_error_count += 1
                    state.history.append(AgentStep(step=state.step + 1, error=parsed.error))
                    trace.write(kind="parse_error", step=state.step + 1, error=parsed.error,
                                raw=response.text[:300],
                                parse_error_count=state.parse_error_count,
                                prompt_tokens=response.prompt_tokens,
                                completion_tokens=response.completion_tokens,
                                latency_ms=response.latency_ms)
                    continue

                if parsed.final_answer is not None:
                    state.answer = parsed.final_answer
                    valid, invalid = self.citation.validate(parsed.final_answer)
                    state.citations, state.invalid_citations = valid, invalid
                    sources = self.citation.sources(valid)
                    invalid_citations = invalid
                    state.history.append(
                        AgentStep(step=state.step + 1, thought=parsed.thought,
                                  is_final=True, observation=parsed.final_answer)
                    )
                    trace.write(kind="final", step=state.step + 1, thought=parsed.thought,
                                answer=parsed.final_answer,
                                citations=valid, sources=sources,
                                invalid_citations=invalid,
                                prompt_tokens=response.prompt_tokens,
                                completion_tokens=response.completion_tokens,
                                latency_ms=response.latency_ms)
                    continue

                tool_result = registry.execute(parsed.action, parsed.action_input)
                observation = tool_result.data if tool_result.ok else f"ERROR: {tool_result.error}"
                state.history.append(
                    AgentStep(step=state.step + 1, thought=parsed.thought, action=parsed.action,
                              action_input=parsed.action_input, observation=observation)
                )
                state.step += 1

                signature = (parsed.action, json.dumps(parsed.action_input, sort_keys=True))
                state.consecutive_same_action = (
                    state.consecutive_same_action + 1 if signature == state.last_signature else 1
                )
                state.last_signature = signature

                trace.write(kind="observation", step=state.step, thought=parsed.thought,
                            action=parsed.action, action_input=parsed.action_input,
                            observation=observation, tool_ok=tool_result.ok,
                            tool_latency_ms=tool_result.latency_ms,
                            tool_meta=tool_result.meta or None,
                            prompt_tokens=response.prompt_tokens,
                            completion_tokens=response.completion_tokens,
                            latency_ms=response.latency_ms)

                # 检索类动作单独留一条记录：查询词、命中片段、发出的来源编号
                if parsed.action in RETRIEVAL_TOOLS:
                    retrieval_count += 1
                    trace.write(kind="retrieval", step=state.step, action=parsed.action,
                                query=parsed.action_input.get("query")
                                or parsed.action_input.get("chunk_id"),
                                hits=tool_result.meta.get("hits"),
                                chunk_ids=tool_result.meta.get("chunk_ids", []),
                                source_ids=tool_result.meta.get("source_ids", []))

            trace_path = str(trace.path)

        latency_ms = int((time.perf_counter() - started) * 1000)
        success = bool(state.answer) and stop_reason == "finished" and not error
        return AgentResult(
            question=question, answer=state.answer, success=success, steps=state.step,
            termination_reason=stop_reason, run_id=run_id, trace_path=trace_path,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            latency_ms=latency_ms, error=error,
            sources=sources, invalid_citations=invalid_citations,
            retrieval_count=retrieval_count,
        )
