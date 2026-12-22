"""全局配置：统一读取 .env 并做类型校验。

设计取舍：
1. 配置集中在一个 dataclass，其他模块只接收 Config 实例，
   不各自读环境变量。这样切换后端、调参数只改一处，也便于单测注入。
2. .env 解析内置实现：装了 python-dotenv 就用它，没装也能读 .env。
   否则「README 让你 cp .env.example .env，结果没装 dotenv，配置全部失效」，
   这类问题在联调时最难排查。
3. 进程环境变量优先于 .env，便于评测脚本临时覆盖参数（与 dotenv 默认行为一致）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    backend: str = "mock"          # mock | openai
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 0.0
    max_tokens: int = 0          # 0 = 不传，走服务端默认；>0 时显式固定，保证消融可比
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

    # 检索工具开关：关闭后不注册 search_docs / read_context，用于消融实验
    enable_retrieval: bool = True

    def validate(self) -> None:
        """真实后端必须给齐三项配置，缺失时立刻报错而不是跑到一半崩。"""
        if self.backend not in {"mock", "openai"}:
            raise ValueError(f"未知的 LLM_BACKEND：{self.backend}（可选 mock / openai）")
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
        if self.max_tokens < 0:
            raise ValueError("MAX_TOKENS 不能为负，0 表示不传并使用服务端默认")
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
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(f"TEMPERATURE 必须在 0..2 之间，当前值：{self.temperature}")
        if self.request_timeout <= 0:
            raise ValueError(f"REQUEST_TIMEOUT 必须大于 0，当前值：{self.request_timeout}")
        if self.max_retries < 0:
            raise ValueError(f"MAX_RETRIES 不能为负，当前值：{self.max_retries}")

    def masked(self) -> dict:
        """可安全打印/写日志的配置快照：密钥只显示是否已配置。"""
        from dataclasses import asdict

        payload = asdict(self)
        payload["api_key"] = "***" if self.api_key else ""
        return payload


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


def read_env_file(path: str | Path) -> dict[str, str]:
    """解析 KEY=VALUE 形式的 .env：支持注释、export 前缀、引号与行尾注释。

    只认最常见的语法（和 python-dotenv 的行为对齐），解析失败时报出行号。
    """
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8-sig")
    values: dict[str, str] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            raise ValueError(f"{file_path} 第 {lineno} 行不是 KEY=VALUE 形式：{raw_line.strip()!r}")
        key, _, raw_value = line.partition("=")
        key = key.strip()
        if not key or not all(ch.isalnum() or ch == "_" for ch in key):
            raise ValueError(f"{file_path} 第 {lineno} 行变量名非法：{key!r}")
        values[key] = _parse_env_value(raw_value.strip(), file_path, lineno)
    return values


def _parse_env_value(raw: str, path: Path, lineno: int) -> str:
    """处理引号（可含 # 与空格）与行尾注释。"""
    if not raw:
        return ""
    if raw[0] in "\"'":
        quote = raw[0]
        end = _find_closing_quote(raw, quote)
        if end < 0:
            raise ValueError(f"{path} 第 {lineno} 行的引号没有闭合：{raw!r}")
        value = raw[1:end]
        if quote == '"':
            value = value.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"').replace("\\\\", "\\")
        return value.strip()
    for marker in (" #", "\t#"):
        position = raw.find(marker)
        if position >= 0:
            raw = raw[:position]
    return raw.strip()


def _find_closing_quote(raw: str, quote: str) -> int:
    index = 1
    while index < len(raw):
        char = raw[index]
        if char == "\\" and quote == '"':
            index += 2
            continue
        if char == quote:
            return index
        index += 1
    return -1


def apply_env_file() -> None:
    """把当前工作目录的 .env 读进进程环境变量（不覆盖已存在的变量）。

    两条路径都锚定 CWD：装了 python-dotenv 时必须显式传 dotenv_path，
    否则 load_dotenv() 会沿调用栈向上找文件，在测试或子目录里读错 .env。
    """
    env_path = Path(".env")
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv  # type: ignore
    except ImportError:
        pass
    else:
        load_dotenv(dotenv_path=env_path, override=False)
        return

    for key, value in read_env_file(env_path).items():
        os.environ.setdefault(key, value)


def load_config(load_env_file: bool = True) -> Config:
    if load_env_file:
        apply_env_file()

    cfg = Config(
        backend=os.getenv("LLM_BACKEND", "mock").strip().lower() or "mock",
        base_url=os.getenv("LLM_BASE_URL", "").strip(),
        api_key=os.getenv("LLM_API_KEY", "").strip(),
        model=os.getenv("LLM_MODEL", "").strip(),
        temperature=_get_float("TEMPERATURE", 0.0),
        max_tokens=_get_int("MAX_TOKENS", 0),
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
