"""文档解析：把 .md / .txt / .docx / .pdf 转成带来源信息的文本块。

设计取舍：
1. 解析失败一律抛 LoadError，由 build_index 逐文件捕获并打印原因。
   绝不静默跳过——「导入成功但没内容」比直接报错更难排查。
2. 每个块都带 section（章节路径）和 page（PDF 才有），来源可定位。
   拿不到页码就不写页码，不人为编造。
3. 第三方解析库延迟导入。只导 .md/.txt 时不需要安装任何依赖。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

MD_SUFFIXES = {".md", ".markdown"}
TEXT_SUFFIXES = {".txt"}
DOCX_SUFFIXES = {".docx"}
PDF_SUFFIXES = {".pdf"}
SUPPORTED_SUFFIXES = MD_SUFFIXES | TEXT_SUFFIXES | DOCX_SUFFIXES | PDF_SUFFIXES

# 低于这个字符数视为「没提到正文」，典型是扫描版 PDF 或纯图片文档
MIN_TEXT_CHARS = 20


class LoadError(Exception):
    """解析失败。消息会直接展示给用户，必须说清具体原因。"""


@dataclass
class Block:
    """一段连续的正文，保留最小来源信息。"""

    text: str
    section: str = ""
    page: int | None = None


@dataclass
class LoadedDoc:
    doc_id: str
    document: str  # 展示给用户的文件名
    path: str
    blocks: list[Block] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return sum(len(b.text) for b in self.blocks)


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def make_doc_id(path: Path) -> str:
    """文件名派生的稳定 ID，只保留字母、数字与中文，避免路径字符污染 chunk_id。"""
    stem = _CTRL_RE.sub("", path.stem)
    safe = re.sub(r"[^\w\u4e00-\u9fff]+", "-", stem, flags=re.UNICODE).strip("-")
    return (safe or "doc")[:32]


def _clean(text: str) -> str:
    return _CTRL_RE.sub("", text).replace("\u3000", " ").strip()


# --------------------------------------------------------------------------- #
# Markdown / 纯文本
# --------------------------------------------------------------------------- #
def _load_markdown(path: Path) -> list[Block]:
    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def section() -> str:
        return " / ".join(title for _, title in stack)

    def flush() -> None:
        text = _clean("\n".join(buffer))
        buffer.clear()
        if text:
            blocks.append(Block(text=text, section=section()))

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _HEADING_RE.match(raw)
        if match:
            flush()
            level = len(match.group(1))
            stack = [(lv, title) for lv, title in stack if lv < level]
            stack.append((level, _clean(match.group(2))))
            continue
        buffer.append(raw)
    flush()
    return blocks


def _load_text(path: Path) -> list[Block]:
    text = _clean(path.read_text(encoding="utf-8", errors="replace"))
    return [Block(text=text)] if text else []


# --------------------------------------------------------------------------- #
# Word
# --------------------------------------------------------------------------- #
def _docx_heading_level(paragraph) -> int:
    """样式名兼容中英文 Word：Heading 2 / 标题 2 都识别为二级标题。"""
    name = (paragraph.style.name or "") if paragraph.style is not None else ""
    match = re.match(r"^(?:Heading|标题)\s*(\d)$", name.strip(), re.I)
    if match:
        return int(match.group(1))
    if name.strip() in {"Title", "标题"}:
        return 1
    return 0


def _load_docx(path: Path) -> list[Block]:
    try:
        import docx  # noqa: F401 - 仅用于探测依赖
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:  # pragma: no cover
        raise LoadError("缺少 python-docx，无法解析 .docx。请执行 pip install python-docx") from exc

    try:
        document = docx.Document(str(path))
    except Exception as exc:  # noqa: BLE001 - 损坏文件统一转成可读提示
        raise LoadError(f"无法打开 Word 文件：{type(exc).__name__}: {exc}") from exc

    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def section() -> str:
        return " / ".join(title for _, title in stack)

    def flush() -> None:
        text = _clean("\n".join(buffer))
        buffer.clear()
        if text:
            blocks.append(Block(text=text, section=section()))

    # 按文档正文顺序遍历段落与表格，否则表格内容会全部落到文末
    body = document.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text = _clean(paragraph.text)
            level = _docx_heading_level(paragraph)
            if level:
                flush()
                stack = [(lv, title) for lv, title in stack if lv < level]
                stack.append((level, text))
                continue
            if text:
                buffer.append(text)
        elif tag == "tbl":
            table = Table(child, document)
            flush()
            rows = []
            for row in table.rows:
                cells = [_clean(cell.text).replace("\n", " ") for cell in row.cells]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                blocks.append(Block(text="\n".join(rows), section=section()))
    flush()
    return blocks


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def _load_pdf(path: Path) -> list[Block]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise LoadError("缺少 pypdf，无法解析 .pdf。请执行 pip install pypdf") from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # noqa: BLE001
        raise LoadError(f"无法打开 PDF：{type(exc).__name__}: {exc}") from exc

    if getattr(reader, "is_encrypted", False):
        raise LoadError("PDF 已加密，无法提取文字")

    blocks: list[Block] = []
    for number, page in enumerate(reader.pages, 1):
        try:
            text = _clean(page.extract_text() or "")
        except Exception as exc:  # noqa: BLE001 - 单页失败不影响其余页
            raise LoadError(f"第 {number} 页文字提取失败：{type(exc).__name__}: {exc}") from exc
        if text:
            blocks.append(Block(text=text, page=number))
    return blocks


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
def load_document(path: str | Path) -> LoadedDoc:
    p = Path(path)
    if not p.is_file():
        raise LoadError(f"文件不存在：{p}")
    suffix = p.suffix.lower()

    if suffix == ".doc":
        raise LoadError("不支持旧版 .doc，请另存为 .docx 后重新导入")
    if suffix in MD_SUFFIXES:
        blocks = _load_markdown(p)
    elif suffix in TEXT_SUFFIXES:
        blocks = _load_text(p)
    elif suffix in DOCX_SUFFIXES:
        blocks = _load_docx(p)
    elif suffix in PDF_SUFFIXES:
        blocks = _load_pdf(p)
    else:
        raise LoadError(
            f"不支持的文件类型 {suffix or '(无扩展名)'}，当前支持 .md / .txt / .docx / .pdf"
        )

    doc = LoadedDoc(doc_id=make_doc_id(p), document=p.name, path=str(p), blocks=blocks)
    if doc.char_count < MIN_TEXT_CHARS:
        raise LoadError(
            f"只提取到 {doc.char_count} 个字符，可能是扫描版 PDF 或纯图片文档；"
            "请换用可直接复制文字的版本"
        )
    return doc
