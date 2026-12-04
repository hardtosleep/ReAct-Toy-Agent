"""循环与解析单测：四类终止条件、格式容错、检索闭环、来源校验。"""
import json
from pathlib import Path

import pytest

from src.agent import Agent, parse_structured_output
from src.config import Config
from src.llm_client import LLMResponse, MockLLMClient


class CountingLLM:
    """每轮换一个表达式，模拟「不重复动作」的模型，用于测步数上限。"""

    def __init__(self):
        self.n = 0

    def chat(self, messages):
        self.n += 1
        return LLMResponse(text=json.dumps({
            "thought": "继续计算", "action": "calculator",
            "action_input": {"expression": f"{self.n}+1"},
        }, ensure_ascii=False))


class RepeatingLLM:
    """永远返回同一动作同一参数，用于测停滞终止。"""

    def chat(self, messages):
        return LLMResponse(text=json.dumps({
            "thought": "再查一次", "action": "weather_mock", "action_input": {"city": "南京"},
        }, ensure_ascii=False))


class BrokenLLM:
    def chat(self, messages):
        return LLMResponse(text="我只是随便说句话，不是 JSON。")


class FencedLLM:
    def __init__(self):
        self.n = 0

    def chat(self, messages):
        self.n += 1
        if self.n == 1:
            return LLMResponse(text='```json\n{"thought":"查一下","action":"calculator",'
                                    '"action_input":{"expression":"2+2"}}\n```')
        return LLMResponse(text='```\n{"thought":"够了","final_answer":"答案是 4"}\n```')


class FabricatingLLM:
    """检索后引用一个从未发出过的来源编号，用于测虚构来源校验。"""

    def __init__(self):
        self.n = 0

    def chat(self, messages):
        self.n += 1
        if self.n == 1:
            return LLMResponse(text=json.dumps({
                "thought": "先检索", "action": "search_docs",
                "action_input": {"query": "提交要求"},
            }, ensure_ascii=False))
        return LLMResponse(text=json.dumps({
            "thought": "编一个来源", "final_answer": "需要提交组员名单 [S9]",
        }, ensure_ascii=False))


def make_agent(llm, tmp_path: Path, max_steps: int = 8, index_dir=None) -> Agent:
    cfg = Config(
        backend="mock",
        max_steps=max_steps,
        trace_dir=str(tmp_path / "traces"),
        index_dir=str(index_dir or (tmp_path / "no-such-index")),
    )
    return Agent(cfg=cfg, llm=llm)


def test_parse_plain_json():
    parsed = parse_structured_output('{"thought":"t","final_answer":"a"}')
    assert parsed.ok and parsed.final_answer == "a"


def test_parse_fenced_json():
    parsed = parse_structured_output('```json\n{"thought":"t","action":"calculator",'
                                     '"action_input":{"expression":"1+1"}}\n```')
    assert parsed.ok and parsed.action == "calculator"
    assert parsed.action_input == {"expression": "1+1"}


def test_parse_json_with_leading_text():
    parsed = parse_structured_output('好的，我的决定是 {"thought":"t","final_answer":"ok"}')
    assert parsed.ok and parsed.final_answer == "ok"


def test_parse_missing_action():
    parsed = parse_structured_output('{"thought":"不知道"}')
    assert not parsed.ok and "缺少" in parsed.error


def test_parse_non_json():
    parsed = parse_structured_output("随便一句话")
    assert not parsed.ok


def test_full_loop_with_mock_backend(tmp_path):
    agent = make_agent(MockLLMClient(), tmp_path)
    result = agent.run("南京今天气温多少？")
    assert result.success
    assert "18" in (result.answer or "")
    assert result.steps == 1
    assert result.termination_reason == "finished"


def test_max_steps_termination(tmp_path):
    agent = make_agent(CountingLLM(), tmp_path, max_steps=2)
    result = agent.run("一直算下去")
    assert result.termination_reason == "max_steps"
    assert not result.success


def test_stall_termination(tmp_path):
    """连续两次同动作同参数即判定停滞；第一次允许通过，故步数为 2。"""
    agent = make_agent(RepeatingLLM(), tmp_path, max_steps=8)
    result = agent.run("重复查询")
    assert result.termination_reason == "stall"
    assert result.steps == 2


def test_parse_error_termination(tmp_path):
    agent = make_agent(BrokenLLM(), tmp_path)
    result = agent.run("格式总是错的")
    assert result.termination_reason == "parse_errors"
    assert result.steps == 0


def test_fenced_output_is_accepted(tmp_path):
    agent = make_agent(FencedLLM(), tmp_path)
    result = agent.run("2+2 等于多少")
    assert result.success and "4" in (result.answer or "")


def test_trace_file_written(tmp_path):
    agent = make_agent(MockLLMClient(), tmp_path)
    result = agent.run("南京今天气温多少？")
    from src.trace import read_trace

    kinds = [r["kind"] for r in read_trace(result.trace_path)]
    assert "start" in kinds and "observation" in kinds and "end" in kinds


# --------------------------------------------------------------------------- #
# 检索闭环与来源
# --------------------------------------------------------------------------- #
def test_doc_question_retrieves_and_cites(tmp_path, index_dir):
    agent = make_agent(MockLLMClient(), tmp_path, index_dir=index_dir)
    result = agent.run("项目需要提交哪些内容？")
    assert result.success
    assert result.retrieval_count >= 1
    assert result.sources, "答案应带可核对来源"
    assert all(s["source_id"].startswith("S") for s in result.sources)
    assert result.invalid_citations == []


def test_retrieval_recorded_in_trace(tmp_path, index_dir):
    from src.trace import read_trace

    agent = make_agent(MockLLMClient(), tmp_path, index_dir=index_dir)
    result = agent.run("项目需要提交哪些内容？")
    records = read_trace(result.trace_path)
    retrieval = [r for r in records if r["kind"] == "retrieval"]
    assert retrieval and retrieval[0]["chunk_ids"]
    final = [r for r in records if r["kind"] == "final"][0]
    assert final["sources"]


def test_fabricated_citation_is_flagged(tmp_path, index_dir):
    agent = make_agent(FabricatingLLM(), tmp_path, index_dir=index_dir)
    result = agent.run("项目需要提交哪些内容？")
    assert result.answer and "[S9]" in result.answer
    assert result.invalid_citations == ["S9"]
    assert result.sources == []


def test_missing_index_is_reported_not_crashed(tmp_path):
    agent = make_agent(MockLLMClient(), tmp_path)
    assert agent.retriever is None
    assert "索引" in agent.index_error
    result = agent.run("项目需要提交哪些内容？")
    # 索引不可用时检索工具会报错，错误被回灌，循环仍需正常收敛或按规则终止
    assert result.termination_reason in {"finished", "max_steps", "stall"}
