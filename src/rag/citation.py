"""来源编号：把片段映射成 [S1]、[S2] 这类可核对的标记。

为什么单独一个模块：
答案里的来源标记必须来自真实工具返回值。如果让模型自己编编号，
就会出现「引用了一个不存在的片段」这种最坏情况——看起来有据可查，
实际上无从核对。这里由程序发号，模型只能用已发出的编号，
答案生成后再由程序校验，把虚构的编号单独列出来。

设计约束：
1. 同一片段在一次运行内只发一个编号，重复检索不会产生 S5、S6 两个别名。
2. 编号在一次运行内单调递增，跨多次检索也不会撞号。
3. 只做「编号是否存在」的校验，不代表答案忠实于原文——这一点在 README 中说明。
"""
from __future__ import annotations

import re

from .chunking import Chunk

# 先取括号组，再在组内找编号：模型实际会写 [S1]、[S1][S2]、[S1, S2]、[S1、S2]、\u3010S1\u3011
# 等多种形式，只认「紧邻方括号的单个编号」会把后几种全判成没有来源，
# 既低估引用有效率，也漏记虚构编号。
_BRACKET_GROUP_RE = re.compile(r"[\[\u3010]([^\[\]\u3010\u3011]{0,60})[\]\u3011]")
_SOURCE_ID_RE = re.compile(r"S(\d{1,3})")


class CitationRegistry:
    def __init__(self) -> None:
        self._by_id: dict[str, Chunk] = {}
        self._id_by_chunk: dict[str, str] = {}
        self._counter = 0

    def issue(self, chunk: Chunk) -> str:
        existing = self._id_by_chunk.get(chunk.chunk_id)
        if existing:
            return existing
        self._counter += 1
        source_id = f"S{self._counter}"
        self._by_id[source_id] = chunk
        self._id_by_chunk[chunk.chunk_id] = source_id
        return source_id

    def get(self, source_id: str) -> Chunk | None:
        return self._by_id.get(source_id.lstrip("[").rstrip("]"))

    @property
    def issued(self) -> list[str]:
        return list(self._by_id)

    def extract(self, text: str) -> list[str]:
        """按出现顺序取出答案中的来源标记，去重。

        只认括号内的编号：裸写的 S1 可能是正文里的型号、章节号，判成引用会虚增来源。
        """
        seen: list[str] = []
        for group in _BRACKET_GROUP_RE.findall(text or ""):
            for number in _SOURCE_ID_RE.findall(group):
                sid = f"S{int(number)}"
                if sid not in seen:
                    seen.append(sid)
        return seen

    def validate(self, text: str) -> tuple[list[str], list[str]]:
        """返回（有效编号, 无效编号）。无效编号即模型虚构的来源。"""
        valid, invalid = [], []
        for sid in self.extract(text):
            (valid if sid in self._by_id else invalid).append(sid)
        return valid, invalid

    def sources(self, source_ids: list[str]) -> list[dict]:
        """把编号展开成可直接展示给用户的来源清单。"""
        payload = []
        for sid in source_ids:
            chunk = self._by_id.get(sid)
            if chunk is None:
                continue
            payload.append(
                {
                    "source_id": sid,
                    "chunk_id": chunk.chunk_id,
                    "document": chunk.document,
                    "section": chunk.section,
                    "page": chunk.page,
                    "label": chunk.source_label,
                }
            )
        return payload
