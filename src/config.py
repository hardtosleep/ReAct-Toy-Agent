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
    request_timeout: int = 30
    max_retries: int = 2
    trace_dir: str = "traces"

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
        request_timeout=_get_int("REQUEST_TIMEOUT", 30),
        max_retries=_get_int("MAX_RETRIES", 2),
        trace_dir=os.getenv("TRACE_DIR", "traces").strip() or "traces",
    )
    cfg.validate()
    return cfg
