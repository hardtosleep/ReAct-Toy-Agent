"""配置阈值、消融开关与判定口径单测（A 的第 1 周交付）。

覆盖三件事：
1. 终止阈值从硬编码改为配置项后，边界校验与判定行为一致；
2. --no-retrieval 摘掉检索工具，且 prompt 明确告知知识库不可用；
3. 判定口径归一化：全角/空白/大小写差异不算答错，`A|B` 表示任一命中即可。
"""
import json

import pytest

from src.agent import Agent
from src.config import Config
from src.llm_client import LLMResponse
from src.run_eval import is_correct, normalize
from src.termination import Decision, check
from src.tools import build_default_registry


class FinalLLM:
    """直接给最终答案，不调工具，用于观察工具清单与提示词。"""

    def chat(self, messages):
        self.messages = messages
        return LLMResponse(text=json.dumps({"thought": "直接回答", "final_answer": "好的"},
                                          ensure_ascii=False))


class _State:
    def __init__(self, **kw):
        self.answer = None
        self.step = 0
        self.max_steps = 8
        self.parse_error_count = 0
        self.consecutive_same_action = 0
        self.__dict__.update(kw)


def test_config_rejects_zero_thresholds():
    with pytest.raises(ValueError, match="MAX_SAME_ACTION"):
        Config(max_same_action=0).validate()
    with pytest.raises(ValueError, match="MAX_PARSE_ERRORS"):
        Config(max_parse_errors=0).validate()


def test_config_defaults_are_present():
    cfg = Config()
    assert cfg.max_same_action == 2
    assert cfg.max_parse_errors == 3
    assert cfg.enable_retrieval is True


def test_termination_uses_configured_same_action_limit():
    state = _State(consecutive_same_action=2)
    assert check(state, max_same_action=2).reason == "stall"
    assert check(state, max_same_action=3) == Decision(False)


def test_termination_uses_configured_parse_error_limit():
    state = _State(parse_error_count=2)
    assert check(state, max_parse_errors=2).reason == "parse_errors"
    assert check(state, max_parse_errors=5) == Decision(False)


def test_registry_without_retrieval_keeps_other_tools():
    registry = build_default_registry(enable_retrieval=False)
    assert "search_docs" not in registry.names
    assert "read_context" not in registry.names
    assert "calculator" in registry.names


def test_registry_with_retrieval_registers_both_tools():
    registry = build_default_registry()
    assert "search_docs" in registry.names and "read_context" in registry.names


def test_agent_tells_model_knowledge_base_is_off(tmp_path):
    cfg = Config(backend="mock", trace_dir=str(tmp_path / "traces"),
                 index_dir=str(tmp_path / "no-index"), enable_retrieval=False)
    llm = FinalLLM()
    agent = Agent(cfg=cfg, llm=llm)

    assert "search_docs" not in agent.registry.names
    result = agent.run("资料里怎么说？")
    system_prompt = llm.messages[0]["content"]
    assert "知识库状态" in system_prompt and "不可用" in system_prompt

    with open(result.trace_path, encoding="utf-8") as fh:
        start = next(json.loads(line) for line in fh if '"start"' in line)
    assert "search_docs" not in start["tools"]


def test_is_correct_tolerates_width_and_spacing():
    item = {"expect_keywords": ["18", "南京"]}
    assert is_correct(item, "南京今天 18 度")
    assert is_correct(item, "南京今天１８度")
    assert is_correct(item, "南 京 今 天 18 度")
    assert not is_correct(item, "南京今天 20 度")


def test_is_correct_supports_alternatives():
    item = {"expect_keywords": ["18|十八", "华氏"]}
    assert is_correct(item, "换算结果是 十八 华氏度")
    assert is_correct(item, "换算结果是 18 华氏度")
    assert not is_correct(item, "换算结果是 20 华氏度")


def test_is_correct_requires_answer():
    assert not is_correct({"expect_keywords": ["任意"]}, None)
    assert not is_correct({"expect_keywords": ["任意"]}, "")


def test_normalize_collapses_fullwidth_and_case():
    assert normalize("ＲＥＡＤＭＥ 文件") == "readme文件"
