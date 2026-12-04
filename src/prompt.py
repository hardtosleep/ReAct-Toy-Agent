"""Prompt 管理：模板加载、工具清单注入、知识库状态、历史渲染。

顺序固定为：system（角色 + 协议 + 工具清单 + 知识库状态）→ few-shot → 当前状态。
固定顺序的价值是可定位：出问题时能确定是哪一段导致的。
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


@lru_cache(maxsize=1)
def load_system_prompt() -> str:
    return (PROMPT_DIR / "system_react.md").read_text(encoding="utf-8").strip()


@lru_cache(maxsize=1)
def load_few_shot() -> tuple[dict, ...]:
    path = PROMPT_DIR / "few_shot.json"
    if not path.exists():
        return ()
    return tuple(json.loads(path.read_text(encoding="utf-8")))


def render_state(state) -> str:
    """把当前状态渲染成 user 消息。历史只保留可公开的决策与观察。"""
    lines = [f"【问题】{state.question}", f"【已执行步骤】{len(state.history)}", "【历史】"]
    if not state.history:
        lines.append("（暂无）")
    else:
        for item in state.history:
            if item.observation is not None:
                lines.append(
                    f"- Step {item.step}: thought={item.thought} | action={item.action} | "
                    f"input={json.dumps(item.action_input or {}, ensure_ascii=False)} | "
                    f"observation: {item.observation}"
                )
            else:
                lines.append(f"- Step {item.step}: 输出格式错误，已提示重试：{item.error}")
    return "\n".join(lines)


def render_index_status(retriever, index_error: str = "") -> str:
    """把知识库状态告知模型。为空时明确说不可用，避免它假装检索过。"""
    if retriever is None or len(retriever) == 0:
        reason = index_error or "索引为空"
        return (
            "## 知识库状态\n"
            f"不可用（{reason}）。此时不要调用 search_docs，也不要声称查阅过资料；"
            "涉及资料内容的问题要直接说明无法访问知识库。"
        )
    return "## 知识库状态\n" + retriever.describe()


def build_messages(state, registry, use_few_shot: bool = True,
                   retriever=None, index_error: str = "") -> list[dict]:
    system = (
        load_system_prompt()
        + "\n\n## 可用工具\n"
        + registry.describe()
        + "\n\n"
        + render_index_status(retriever, index_error)
        + "\n\n再次强调：只返回一个 JSON 对象。"
    )
    messages: list[dict] = [{"role": "system", "content": system}]
    if use_few_shot:
        messages.extend(dict(item) for item in load_few_shot())
    messages.append({"role": "user", "content": render_state(state)})
    return messages
