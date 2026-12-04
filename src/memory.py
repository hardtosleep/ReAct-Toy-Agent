"""短期记忆：对话窗口 + 早期轮次压缩。

本模块刻意保持简单：不做向量检索，只做「保留最近 N 轮 + 早期折叠成一行摘要」。
它的作用是为消融实验 A2 提供可开关的变量，而不是追求记忆能力上限。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Memory:
    window: int = 5
    enabled: bool = True
    _turns: list[tuple[str, str]] = field(default_factory=list)
    _summary: str = ""

    def append(self, user_text: str, assistant_text: str) -> None:
        if not self.enabled:
            return
        self._turns.append((user_text, assistant_text))
        if len(self._turns) > self.window:
            dropped = self._turns[: -self.window]
            self._turns = self._turns[-self.window:]
            self._summary = self._fold(dropped)

    @staticmethod
    def _fold(turns: list[tuple[str, str]]) -> str:
        """把被挤出的轮次压成一行，避免上下文无限增长。"""
        heads = [f"{u[:24]}→{a[:24]}" for u, a in turns]
        return "早期对话摘要：" + "；".join(heads)

    def render(self) -> str:
        if not self.enabled or not self._turns:
            return ""
        parts = []
        if self._summary:
            parts.append(self._summary)
        parts.extend(f"用户：{u}\n助手：{a}" for u, a in self._turns)
        return "\n".join(parts)

    def clear(self) -> None:
        self._turns.clear()
        self._summary = ""
