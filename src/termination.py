"""终止判定：四类终止条件集中在一处，避免散落在循环里。

判定顺序即优先级：
1. 已有答案 → finished
2. 步数耗尽 → max_steps
3. 连续解析失败 → parse_errors
4. 连续同动作 → stall（防无意义空转）
"""
from __future__ import annotations

from dataclasses import dataclass

MAX_PARSE_ERRORS = 3
MAX_SAME_ACTION = 2


@dataclass
class Decision:
    should_stop: bool
    reason: str = ""
    answer: str | None = None


def check(
    state,
    max_parse_errors: int = MAX_PARSE_ERRORS,
    max_same_action: int = MAX_SAME_ACTION,
) -> Decision:
    if state.answer is not None:
        return Decision(True, "finished", state.answer)
    if state.step >= state.max_steps:
        return Decision(True, "max_steps")
    if state.parse_error_count >= max_parse_errors:
        return Decision(True, "parse_errors")
    if state.consecutive_same_action >= max_same_action:
        return Decision(True, "stall")
    return Decision(False)
