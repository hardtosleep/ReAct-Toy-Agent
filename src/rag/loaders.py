"""文档解析：把 .md / .txt / .docx / .pdf 转成带来源信息的文本块。

设计取舍：
1. 解析失败一律抛 LoadError，由 build_index / DocIndex.build 逐文件捕获并打印原因。
   绝不静默跳过——「导入成功但没内容」比直接报错更难排查。
2. 每个块都带 section（章节路径）和 page（PDF 才有），来源可定位；
   拿不到页码就不写页码，不人为编造。
3. 第三方解析库延迟导入。只导 .md/.txt 时不需要安装任何依赖。

成员 C 维护。相比初版补齐的解析质量（用例见 tests/test_parsing.py）：

- Markdown：围栏代码块里的 ``#`` 不再被当成标题，表格按行拆块，引用块去掉 ``>``，
  段落按空行合并，保留段落边界，分块时不会被整节糊成一块。
- Word：段落与表格严格按正文顺序交错；表格每行单独成块（引用能落到具体一行）；
  合并单元格产生的重复文字去重；遇到内容控件（w:sdt）给出告警。
- PDF：单页提取失败只跳过该页并记入 ``LoadedDoc.warnings``，不再整份失败；
  加密文件与扫描件分别给出可执行的提示。
- 编码：UTF-8 → GB18030 依次尝试；都不行才报错，不用 errors="replace" 静默写乱码。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

MD_SUFFIXES = {".md", ".markdown"}
TEXT_SUFFIXES = {".txt"}
DOCX_SUFFIXES = {".docx"}
PDF_SUFFIXES = {".pdf"}
LEGACY_SUFFIXES = {".doc", ".rtf"}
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
    # 非致命提示，例如「3/20 页未提取到文字」「2 个表格按行展开」
    warnings: list[str] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return sum(len(b.text) for b in self.blocks)


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^(```|~~~)")
_TABLE_SEPARATOR_RE = re.compile(r"^[\|\-:\s]+$")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_HEADING_STYLE_RE = re.compile(r"^(?:Heading|标题)\s*(\d)$", re.IGNORECASE)
_SECTION_SEP = " / "


def make_doc_id(path: Path) -> str:
    """文件名派生的稳定 ID，只保留字母、数字与中文，避免路径字符污染 chunk_id。"""
    stem = _CTRL_RE.sub("", path.stem)
    safe = re.sub(r"[^\w\u4e00-\u9fff]+", "-", stem, flags=re.UNICODE).strip("-")
    return (safe or "doc")[:32]


def _clean(text: str) -> str:
    return _CTRL_RE.sub("", text).replace("\u3000", " ").strip()


def _section(stack: list[tuple[int, str]]) -> str:
    return _SECTION_SEP.join(title for _, title in stack)


def _read_text(path: Path) -> str:
    """UTF-8 → GB18030 依次尝试；都失败就报错，不静默替换成乱码。"""
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise LoadError(
        f"无法识别文本编码（已尝试 UTF-8、GB18030）：{path.name}，请另存为 UTF-8 后重试"
    )


# --------------------------------------------------------------------------- #
# Markdown / 纯文本
# --------------------------------------------------------------------------- #
def _load_markdown(path: Path) -> tuple[list[Block], list[str]]:
    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    in_fence = False
    warnings: list[str] = []

    def flush() -> None:
        text = _clean(" ".join(buffer))
        buffer.clear()
        if text:
            blocks.append(Block(text=text, section=_section(stack)))

    for raw in _read_text(path).splitlines():
        line = raw.strip()

        if in_fence:
            if _FENCE_RE.match(line):
                in_fence = False
                flush()
            elif line:
                buffer.append(line)
            continue

        if _FENCE_RE.match(line):
            flush()
            in_fence = True
            continue

        if not line:
            flush()
            continue

        match = _HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            stack = [(lv, title) for lv, title in stack if lv < level]
            stack.append((level, _clean(match.group(2))))
            continue

        if line.startswith("|") and line.count("|") >= 2:
            flush()
            if not _TABLE_SEPARATOR_RE.match(line):
                cells = [_clean(cell) for cell in line.strip("|").split("|")]
                cells = [cell for cell in cells if cell]
                if cells:
                    blocks.append(Block(text=" | ".join(cells), section=_section(stack)))
            continue

        if line.startswith(">"):
            buffer.append(_clean(re.sub(r"^>+\s*", "", line)))
            continue

        buffer.append(line)

    flush()
    if not any(block.section for block in blocks):
        warnings.append("未识别到 Markdown 标题（#），全部片段归入默认章节")
    return blocks, warnings


def _load_text(path: Path) -> tuple[list[Block], list[str]]:
    """纯文本按空行分段；没有章节结构，来源只能定位到片段。"""
    paragraphs: list[str] = []
    for chunk in re.split(r"\n\s*\n", _read_text(path).replace("\r\n", "\n")):
        lines = [_clean(line) for line in chunk.split("\n")]
        merged = _clean(" ".join(line for line in lines if line))
        if merged:
            paragraphs.append(merged)
    blocks = [Block(text=paragraph) for paragraph in paragraphs]
    warnings = ["纯文本不含章节结构，来源只能定位到片段序号"] if blocks else []
    return blocks, warnings


# --------------------------------------------------------------------------- #
# Word
# --------------------------------------------------------------------------- #
def _docx_heading_level(paragraph) -> int:
    """样式名兼容中英文 Word：Heading 2 / 标题 2 都识别为二级标题。"""
    name = (paragraph.style.name or "") if paragraph.style is not None else ""
    match = _HEADING_STYLE_RE.match(name.strip())
    if match:
        return int(match.group(1))
    if name.strip() in {"Title", "标题"}:
        return 1
    return 0


def _dedupe_consecutive(values: list[str]) -> list[str]:
    """合并单元格会让同一段文字重复出现，去掉连续的重复项。"""
    result: list[str] = []
    for value in values:
        if not result or result[-1] != value:
            result.append(value)
    return result


def _load_docx(path: Path) -> tuple[list[Block], list[str]]:
    try:
        import docx  # noqa: F401 - 仅用于探测依赖
        from docx.oxml.ns import qn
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
    warnings: list[str] = []
    table_count = 0

    def flush() -> None:
        text = _clean(" ".join(buffer))
        buffer.clear()
        if text:
            blocks.append(Block(text=text, section=_section(stack)))

    # 按文档正文顺序遍历段落与表格，否则表格内容会全部落到文末
    for child in document.element.body.iterchildren():
        tag = child.tag
        if tag == qn("w:p"):
            paragraph = Paragraph(child, document)
            text = _clean(paragraph.text)
            if not text:
                continue
            level = _docx_heading_level(paragraph)
            if level:
                flush()
                stack = [(lv, title) for lv, title in stack if lv < level]
                stack.append((level, text))
                continue
            buffer.append(text)
        elif tag == qn("w:tbl"):
            flush()
            table = Table(child, document)
            table_count += 1
            for row in table.rows:
                cells = [_clean(cell.text).replace("\n", " ") for cell in row.cells]
                cells = _dedupe_consecutive([cell for cell in cells if cell])
                if cells:
                    blocks.append(Block(text=" | ".join(cells), section=_section(stack)))
        elif tag == qn("w:sdt"):
            warnings.append("文档含内容控件（w:sdt），其中的文字可能未全部导入，请人工核对")

    flush()
    if table_count:
        warnings.append(f"{table_count} 个表格已按行展开为文本块")
    return blocks, warnings


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def _load_pdf(path: Path) -> tuple[list[Block], list[str]]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise LoadError("缺少 pypdf，无法解析 .pdf。请执行 pip install pypdf") from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # noqa: BLE001
        raise LoadError(f"无法打开 PDF：{type(exc).__name__}: {exc}") from exc

    if getattr(reader, "is_encrypted", False):
        try:
            decrypted = reader.decrypt("")
        except Exception:  # noqa: BLE001
            decrypted = 0
        if not decrypted:
            raise LoadError(
                "PDF 已加密，无法提取文字。请先解除密码（另存为无密码版本）后重新导入"
            )

    blocks: list[Block] = []
    warnings: list[str] = []
    empty_pages = 0
    try:
        pages = list(reader.pages)
    except Exception as exc:  # noqa: BLE001
        raise LoadError(f"PDF 页数读取失败：{type(exc).__name__}: {exc}") from exc

    for number, page in enumerate(pages, 1):
        try:
            text = _clean(page.extract_text() or "")
        except Exception:  # noqa: BLE001 - 单页失败不影响其余页
            text = ""
        if not text:
            empty_pages += 1
            continue
        blocks.append(Block(text=text, page=number))

    if empty_pages:
        warnings.append(f"{empty_pages}/{len(pages)} 页未提取到文字（可能是图片页），已跳过")
    return blocks, warnings


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
def load_document(
    path: str | Path,
    doc_id: str | None = None,
    min_extract_chars: int | None = None,
) -> LoadedDoc:
    """解析单个文件。

    Args:
        path: 文件路径。
        doc_id: 文档编号；缺省用文件名派生（DocIndex.build 会统一改写成 d01、d02…）。
        min_extract_chars: 最少提取字符数，低于该值视为扫描件/空文档；缺省用 MIN_TEXT_CHARS。

    Raises:
        LoadError: 文件不存在、格式不支持、旧版 doc、加密、扫描件或内容为空。
    """
    p = Path(path)
    if not p.is_file():
        raise LoadError(f"文件不存在：{p}")
    if p.name.startswith("~$"):
        raise LoadError("这是 Word 打开文档时产生的临时锁文件（~$ 开头），不是正文，已跳过")

    suffix = p.suffix.lower()
    if suffix in LEGACY_SUFFIXES:
        raise LoadError(f"不支持旧版 {suffix}，请另存为 .docx 后重新导入")
    if suffix in MD_SUFFIXES:
        blocks, warnings = _load_markdown(p)
    elif suffix in TEXT_SUFFIXES:
        blocks, warnings = _load_text(p)
    elif suffix in DOCX_SUFFIXES:
        blocks, warnings = _load_docx(p)
    elif suffix in PDF_SUFFIXES:
        blocks, warnings = _load_pdf(p)
    else:
        raise LoadError(
            f"不支持的文件类型 {suffix or '(无扩展名)'}，当前支持 .md / .txt / .docx / .pdf"
        )

    doc = LoadedDoc(
        doc_id=doc_id or make_doc_id(p),
        document=p.name,
        path=str(p),
        blocks=blocks,
        warnings=warnings,
    )
    _check_extracted_text(doc, MIN_TEXT_CHARS if min_extract_chars is None else min_extract_chars)
    return doc


def _check_extracted_text(doc: LoadedDoc, min_chars: int) -> None:
    """文本量检查。提示统一带「提取」二字，一眼能分清是扫描件还是空文件。"""
    chars = doc.char_count
    is_pdf = doc.document.lower().endswith(".pdf")
    if chars == 0:
        if is_pdf:
            raise LoadError(
                "PDF 没有提取到任何文字，可能是扫描版或纯图片 PDF；"
                "本项目不做 OCR，请换用可直接复制文字的版本"
            )
        raise LoadError(f"没有提取到任何文字：{doc.document}（空文件，或内容全在图片里）")
    if chars < min_chars:
        if is_pdf:
            raise LoadError(
                f"PDF 只提取到 {chars} 个字符（阈值 {min_chars}），可能是扫描版 PDF 或纯图片文档；"
                "本项目不做 OCR，请换用可直接复制文字的版本"
            )
        if doc.document.lower().endswith(".docx"):
            raise LoadError(
                f"Word 只提取到 {chars} 个字符（阈值 {min_chars}），"
                "可能内容为空或正文全是图片；请补充正文后重新导入"
            )
        raise LoadError(
            f"只提取到 {chars} 个字符（阈值 {min_chars}），可能是空文件或内容全在图片里；"
            "请补充正文后重新导入"
        )
