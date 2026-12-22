"""分块：把文档切成带编号的片段。

设计取舍：
1. 先按章节边界切，再按长度切。跨章节的片段会让来源标注指错地方。
2. 长段落按句读切开，不硬截断字符，避免一句话被劈成两半。
3. 片段之间保留少量重叠（默认 80 字），防止关键结论正好落在切口。
4. chunk_id 形如 doc01-c003，稳定可复现：只要文档和参数不变，编号不变。
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .loaders import LoadedDoc

_SENTENCE_RE = re.compile(r"(?<=[。！？；!?;])|\n+")

DEFAULT_MAX_CHARS = 500
DEFAULT_OVERLAP = 80
MAX_CHUNKS_PER_DOC = 2000


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    document: str
    section: str
    page: int | None
    order: int
    text: str

    @property
    def source_label(self) -> str:
        """人类可读的来源描述，供 CLI 输出与 track 记录使用。"""
        parts = [self.document]
        if self.section:
            parts.append(self.section)
        if self.page is not None:
            parts.append(f"第 {self.page} 页")
        parts.append(self.chunk_id)
        return " · ".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "Chunk":
        return cls(
            chunk_id=payload["chunk_id"],
            doc_id=payload["doc_id"],
            document=payload["document"],
            section=payload.get("section", ""),
            page=payload.get("page"),
            order=int(payload.get("order", 0)),
            text=payload["text"],
        )


def split_long_text(text: str, max_chars: int) -> list[str]:
    """按句读切开超长段落；单句仍然超长时才硬切。"""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    pieces: list[str] = []
    buffer = ""
    for sentence in _SENTENCE_RE.split(text):
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if buffer.strip():
                pieces.append(buffer.strip())
                buffer = ""
            for start in range(0, len(sentence), max_chars):
                pieces.append(sentence[start : start + max_chars].strip())
            continue
        if len(buffer) + len(sentence) > max_chars:
            pieces.append(buffer.strip())
            buffer = sentence
        else:
            buffer += sentence
    if buffer.strip():
        pieces.append(buffer.strip())
    return [p for p in pieces if p]


def chunk_document(
    doc: LoadedDoc,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    if max_chars < 80:
        raise ValueError("max_chars 过小（<80），切出的片段没有检索价值")
    overlap = max(0, min(overlap, max_chars // 2))

    chunks: list[Chunk] = []
    buffer: list[str] = []
    current = {"section": "", "page": None}

    def emit(carry_overlap: bool) -> None:
        nonlocal buffer
        text = "\n".join(buffer).strip()
        buffer = []
        if not text or len(chunks) >= MAX_CHUNKS_PER_DOC:
            return
        order = len(chunks) + 1
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}-c{order:03d}",
                doc_id=doc.doc_id,
                document=doc.document,
                section=current["section"],
                page=current["page"],
                order=order,
                text=text,
            )
        )
        if carry_overlap and overlap:
            tail = text[-overlap:].strip()
            if tail:
                buffer = [tail]

    for block in doc.blocks:
        text = block.text.strip()
        if not text:
            continue
        # 章节或页码变化先结算，避免 PDF 多页合成一个片段后只标最后一页。
        if buffer and (
            block.section != current["section"] or block.page != current["page"]
        ):
            emit(carry_overlap=False)
        current["section"] = block.section or current["section"]
        current["page"] = block.page if block.page is not None else current["page"]

        for piece in split_long_text(text, max_chars):
            while True:
                joined = "\n".join(buffer)
                if not buffer or len(joined) + 1 + len(piece) <= max_chars:
                    buffer.append(piece)
                    break
                emit(carry_overlap=True)
                # 只剩重叠尾巴且仍放不下：丢弃尾巴，避免原地打转
                if len(buffer) == 1 and len(buffer[0]) + 1 + len(piece) > max_chars:
                    buffer = [piece]
                    break
    emit(carry_overlap=False)
    return chunks[:MAX_CHUNKS_PER_DOC]


def chunk_documents(
    docs: list[LoadedDoc],
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, max_chars=max_chars, overlap=overlap))
    return chunks
