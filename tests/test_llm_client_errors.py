"""LLM 客户端加固部分单测（成员 C）：统计、错误分级与提示。

真实后端需要 openai 包与网络，这里只测纯函数与 mock 后端；
真实调用路径由评测阶段端到端覆盖。
"""
import pytest

from src.config import Config
from src.llm_client import (
    LLMResponse,
    LLMStats,
    MockLLMClient,
    _error_hint,
    _is_format_rejection,
    _status_code,
    build_client,
)


class _FakeError(Exception):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code


# --------------------------------------------------------------------------- #
# 统计
# --------------------------------------------------------------------------- #
def test_mock_client_accumulates_stats():
    client = MockLLMClient()
    messages = [{"role": "user", "content": "【问题】计算 (3+4)*5\n【已执行步骤】0\n【历史】\n（暂无）"}]

    first = client.chat(messages)
    client.chat(messages)

    assert isinstance(first, LLMResponse)
    assert client.stats.calls == 2
    assert client.stats.total_tokens > 0
    assert client.stats.prompt_tokens == 2 * first.prompt_tokens


def test_stats_as_dict_has_expected_fields():
    payload = LLMStats(calls=1, retries=2, failures=3, prompt_tokens=4, completion_tokens=5).as_dict()
    assert payload == {
        "calls": 1,
        "retries": 2,
        "failures": 3,
        "prompt_tokens": 4,
        "completion_tokens": 5,
        "total_tokens": 9,
        "latency_ms": 0,
    }


def test_response_total_tokens():
    assert LLMResponse(text="x", prompt_tokens=3, completion_tokens=4).total_tokens == 7


# --------------------------------------------------------------------------- #
# 错误分级
# --------------------------------------------------------------------------- #
def test_status_code_from_attribute():
    assert _status_code(_FakeError("boom", 429)) == 429
    assert _status_code(RuntimeError("no status")) is None
    assert _status_code(None) is None


def test_status_code_from_nested_response():
    class _Response:
        status_code = 503

    exc = RuntimeError("server")
    exc.response = _Response()  # type: ignore[attr-defined]
    assert _status_code(exc) == 503


@pytest.mark.parametrize(
    ("exc", "keyword"),
    [
        (_FakeError("bad key", 401), "LLM_API_KEY"),
        (_FakeError("forbidden", 403), "LLM_API_KEY"),
        (_FakeError("no model", 404), "LLM_MODEL"),
        (_FakeError("slow down", 429), "限流"),
        (_FakeError("server", 500), "内部错误"),
        (TimeoutError("timed out"), "超时"),
    ],
)
def test_error_hint_is_actionable(exc, keyword):
    assert keyword in _error_hint(exc)


def test_error_hint_empty_for_unknown_error():
    assert _error_hint(ValueError("???") ) == ""


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_FakeError("unsupported response_format", 400), True),
        (_FakeError("bad request", 400), True),
        (_FakeError("server error", 500), False),
        (_FakeError("auth", 401), False),
    ],
)
def test_format_rejection_detection(exc, expected):
    assert _is_format_rejection(exc) is expected


def test_build_client_mock_and_unknown():
    assert isinstance(build_client(Config(backend="mock")), MockLLMClient)
    with pytest.raises(ValueError):
        build_client(Config(backend="nope"))


def test_openai_call_passes_max_tokens_only_when_configured():
    from src.llm_client import OpenAICompatClient

    captured = []

    class _FakeResponse:
        choices = [type("Choice", (), {"message": type("Msg", (), {"content": "{}"})()})()]
        usage = None

    class _FakeCompletions:
        def create(self, **kwargs):
            captured.append(kwargs)
            return _FakeResponse()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = _FakeChat()

    client = OpenAICompatClient.__new__(OpenAICompatClient)
    client._client = _FakeOpenAI()
    client.stats = LLMStats()

    client._cfg = Config(max_tokens=0)
    client._call([], force_json=False)
    assert "max_tokens" not in captured[-1]

    client._cfg = Config(max_tokens=1024)
    client._call([], force_json=True)
    assert captured[-1]["max_tokens"] == 1024
    assert captured[-1]["response_format"] == {"type": "json_object"}
