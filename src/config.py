"""全局配置：统一读取 .env 并做类型校验。

设计取舍：配置集中在一个 dataclass，其他模块只接收 Config 实例，
不各自读环境变量。这样切换后端、调参数只改一处，也便于单测注入。
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Config:
    backend: str = "mock"          # mock | openai
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 0.0
    max_steps: int = 8
    # 终止阈值：连续同一动作达到该值判停滞，连续解析失败达到该值判格式失控
    max_same_action: int = 2
    max_parse_errors: int = 3
    request_timeout: int = 30
    max_retries: int = 2
    trace_dir: str = "traces"

    # 文档检索（RAG）
    docs_dir: str = "data/docs"
    index_dir: str = "data/index"
    top_k: int = 5
    max_top_k: int = 10
    context_window: int = 1
    chunk_size: int = 500
    chunk_overlap: int = 80

    # 演示工具（weather_mock）默认开启，关闭后工具集只剩检索与计算
    include_demo_tools: bool = True

    # 检索工具开关：关闭后不注册 search_docs / read_context，用于消融 A5
    enable_retrieval: bool = True

    def validate(self) -> None:
        """真实后端必须给齐三项配置，缺失时立刻报错而不是跑到一半崩。"""
        if self.backend == "openai":
            missing = [
                name
                for name, value in (
                    ("LLM_BASE_URL", self.base_url),
                    ("LLM_API_KEY", self.api_key),
                    ("LLM_MODEL", self.model),
                )
                if not value
            ]
            if missing:
                raise ValueError(
                    "LLM_BACKEND=openai 时缺少配置：" + ", ".join(missing)
                    + "。请复制 .env.example 为 .env 并填写，或改用 LLM_BACKEND=mock。"
                )
        if self.max_steps < 1:
            raise ValueError("MAX_STEPS 必须 >= 1")
        if self.max_same_action < 1:
            raise ValueError("MAX_SAME_ACTION 必须 >= 1，否则第一轮动作就会被判停滞")
        if self.max_parse_errors < 1:
            raise ValueError("MAX_PARSE_ERRORS 必须 >= 1")
        if not 1 <= self.top_k <= self.max_top_k:
            raise ValueError(f"TOP_K 必须在 1..{self.max_top_k} 之间，当前值：{self.top_k}")
        if self.chunk_size < 80:
            raise ValueError("CHUNK_SIZE 过小（<80），切出的片段没有检索价值")
        if not 0 <= self.chunk_overlap <= self.chunk_size // 2:
            raise ValueError("CHUNK_OVERLAP 必须在 0..CHUNK_SIZE/2 之间")


def _get_float(key: str, default: float) -> float:
    raw = os.getenv(key, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{key} 必须是数字，当前值：{raw!r}") from exc


def _get_int(key: str, default: int) -> int:
    raw = os.getenv(key, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{key} 必须是整数，当前值：{raw!r}") from exc


def _get_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def load_config(load_env_file: bool = True) -> Config:
    if load_env_file:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            # 未安装 python-dotenv 时退化为只读真实环境变量，不影响运行
            pass

    cfg = Config(
        backend=os.getenv("LLM_BACKEND", "mock").strip().lower() or "mock",
        base_url=os.getenv("LLM_BASE_URL", "").strip(),
        api_key=os.getenv("LLM_API_KEY", "").strip(),
        model=os.getenv("LLM_MODEL", "").strip(),
        temperature=_get_float("TEMPERATURE", 0.0),
        max_steps=_get_int("MAX_STEPS", 8),
        max_same_action=_get_int("MAX_SAME_ACTION", 2),
        max_parse_errors=_get_int("MAX_PARSE_ERRORS", 3),
        request_timeout=_get_int("REQUEST_TIMEOUT", 30),
        max_retries=_get_int("MAX_RETRIES", 2),
        trace_dir=os.getenv("TRACE_DIR", "traces").strip() or "traces",
        docs_dir=os.getenv("DOCS_DIR", "data/docs").strip() or "data/docs",
        index_dir=os.getenv("INDEX_DIR", "data/index").strip() or "data/index",
        top_k=_get_int("TOP_K", 5),
        max_top_k=_get_int("MAX_TOP_K", 10),
        context_window=_get_int("CONTEXT_WINDOW", 1),
        chunk_size=_get_int("CHUNK_SIZE", 500),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 80),
        include_demo_tools=_get_bool("ENABLE_DEMO_TOOLS", True),
        enable_retrieval=_get_bool("ENABLE_RETRIEVAL", True),
    )
    cfg.validate()
    return cfg
