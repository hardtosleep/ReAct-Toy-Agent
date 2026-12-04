"""LLM 客户端单测：后端选择、mock 行为、配置校验。"""
import json

import pytest

from src.config import Config, load_config
from src.llm_client import MockLLMClient, build_client


def _messages(question: str, steps: int = 0, observation: str = "") -> list[dict]:
    history = f"- Step 1: thought=x | action=weather_mock | input={{}} | observation: {observation}" if steps else "（暂无）"
    return [
        {"role": "system", "content": "系统提示"},
        {"role": "user", "content": f"【问题】{question}\n【已执行步骤】{steps}\n【历史】\n{history}"},
    ]


def test_build_client_mock():
    client = build_client(Config(backend="mock"))
    assert isinstance(client, MockLLMClient)


def test_build_client_unknown_backend():
    with pytest.raises(ValueError):
        build_client(Config(backend="nope"))


def test_openai_backend_requires_config():
    with pytest.raises(ValueError) as exc:
        load_config(load_env_file=False)
        Config(backend="openai").validate()
    assert "LLM_API_KEY" in str(exc.value)


def test_mock_weather_first_step():
    reply = MockLLMClient().chat(_messages("南京今天气温多少？"))
    payload = json.loads(reply.text)
    assert payload["action"] == "weather_mock"
    assert payload["action_input"]["city"] == "南京"


def test_mock_weather_second_step():
    reply = MockLLMClient().chat(_messages("南京今天气温多少？", steps=1, observation="南京当前天气：18C 晴"))
    payload = json.loads(reply.text)
    assert "final_answer" in payload
    assert "18" in payload["final_answer"]


def test_mock_doc_question_uses_search_docs():
    payload = json.loads(MockLLMClient().chat(_messages("项目需要提交哪些内容？")).text)
    assert payload["action"] == "search_docs"
    assert payload["action_input"]["query"]


def test_mock_doc_answer_carries_citation():
    observation = json.dumps({
        "ok": True,
        "results": [{
            "source_id": "S1", "chunk_id": "d01-c001", "document": "a.md",
            "section": "提交要求", "score": 3.2,
            "text": "需要提交公开仓库链接与组员名单。",
        }],
    }, ensure_ascii=False)
    payload = json.loads(
        MockLLMClient().chat(_messages("项目需要提交哪些内容？", steps=1, observation=observation)).text
    )
    assert "final_answer" in payload
    assert "[S1]" in payload["final_answer"]
    assert "组员名单" in payload["final_answer"]


def test_mock_reports_missing_material_when_no_hit():
    observation = json.dumps({"ok": True, "results": [], "message": "未检索到相关片段。"}, ensure_ascii=False)
    payload = json.loads(
        MockLLMClient().chat(_messages("项目需要提交哪些内容？", steps=1, observation=observation)).text
    )
    assert "未找到" in payload["final_answer"]


def test_mock_arithmetic_uses_calculator():
    payload = json.loads(MockLLMClient().chat(_messages("计算 (3+4)*5 等于多少？")).text)
    assert payload["action"] == "calculator"
    assert "3+4" in payload["action_input"]["expression"]


def test_mock_returns_token_estimate():
    reply = MockLLMClient().chat(_messages("南京今天气温多少？"))
    assert reply.prompt_tokens > 0 and reply.completion_tokens > 0
