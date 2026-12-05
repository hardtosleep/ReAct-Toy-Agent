"""解析层单测（成员 C）。

覆盖 Markdown 围栏/表格/引用、纯文本编码与分段、Word 表格逐行成块、
PDF 单页失败与加密/扫描件判定，以及各类失败的提示语。
"""
import sys
import types

import pytest

from src.rag.loaders import LoadError, load_document

MD = "\n".join([
    "# 项目说明",
    "",
    "## 提交要求",
    "",
    "需要提交公开仓库链接。",
    "",
    "- 组员名单",
    "- 分工说明",
    "",
    "```python",
    "# 这行是代码里的井号，不是标题",
    "print(1)",
    "```",
    "",
    "| 指标 | 数值 |",
    "| --- | --- |",
    "| 准确率 | 0.8 |",
    "",
    "> 引用块的内容。",
    "",
    "## 终止条件",
    "",
    "步数达到上限即终止。",
    "",
])


def _write(path, text: str, encoding: str = "utf-8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding=encoding)
    return path


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
def test_markdown_section_path_uses_slash(tmp_path):
    doc = load_document(_write(tmp_path / "a.md", MD))
    sections = {block.section for block in doc.blocks}
    assert "项目说明 / 提交要求" in sections
    assert "项目说明 / 终止条件" in sections


def test_markdown_code_fence_is_not_a_heading(tmp_path):
    doc = load_document(_write(tmp_path / "a.md", MD))
    joined = "\n".join(block.text for block in doc.blocks)
    # 代码里的「# 这行是代码里的井号」不能变成章节标题
    assert "项目说明 / 提交要求 / 这行是代码里的井号" not in joined
    assert "# 这行是代码里的井号" in joined


def test_markdown_table_rows_become_blocks(tmp_path):
    doc = load_document(_write(tmp_path / "a.md", MD))
    texts = [block.text for block in doc.blocks]
    assert "指标 | 数值" in texts
    assert "准确率 | 0.8" in texts


def test_markdown_blockquote_and_paragraphs(tmp_path):
    doc = load_document(_write(tmp_path / "a.md", MD))
    texts = [block.text for block in doc.blocks]
    assert "引用块的内容。" in texts
    # 段落按空行切开：正文段落与列表段落分别成块
    assert any(text.startswith("需要提交公开仓库链接") for text in texts)


def test_markdown_paragraph_lines_are_joined(tmp_path):
    doc = load_document(
        _write(tmp_path / "wrap.md", "# 标题\n\n第一行内容写得长一些。\n第二行内容也写得长一些。\n")
    )
    assert any(block.text == "第一行内容写得长一些。 第二行内容也写得长一些。" for block in doc.blocks)


def test_markdown_without_headings_warns(tmp_path):
    doc = load_document(_write(tmp_path / "plain.md", "只有正文，没有标题。" * 3))
    assert doc.blocks and all(block.section == "" for block in doc.blocks)
    assert any("标题" in warning for warning in doc.warnings)


# --------------------------------------------------------------------------- #
# 纯文本与编码
# --------------------------------------------------------------------------- #
def test_gbk_text_is_decoded(tmp_path):
    path = tmp_path / "gbk.txt"
    path.write_bytes("中文编码测试，这一句需要足够长才能通过最小字符数阈值检查。".encode("gb18030"))
    doc = load_document(path)
    assert "中文编码测试" in doc.blocks[0].text


def test_text_splits_paragraphs(tmp_path):
    doc = load_document(_write(tmp_path / "b.txt", "第一段内容足够长了。\n\n第二段内容也足够长。\n"))
    assert [block.text for block in doc.blocks] == ["第一段内容足够长了。", "第二段内容也足够长。"]


# --------------------------------------------------------------------------- #
# Word
# --------------------------------------------------------------------------- #
def test_docx_table_rows_and_sections(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "spec.docx"
    document = docx.Document()
    document.add_heading("1. 需求", level=1)
    document.add_paragraph("正文段落，需要足够长以满足最小字符数限制。")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "编号"
    table.cell(0, 1).text = "需求"
    table.cell(1, 0).text = "FR-01"
    table.cell(1, 1).text = "接收问题"
    document.add_heading("1.1 细节", level=2)
    document.add_paragraph("细节段落也需要足够长以通过阈值。")
    document.save(str(path))

    doc = load_document(path)
    texts = [block.text for block in doc.blocks]
    assert "编号 | 需求" in texts
    assert "FR-01 | 接收问题" in texts
    located = next(block for block in doc.blocks if block.text.startswith("细节段落"))
    assert located.section == "1. 需求 / 1.1 细节"
    assert any("表格" in warning for warning in doc.warnings)


def test_docx_too_short_is_rejected(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "tiny.docx"
    document = docx.Document()
    document.add_paragraph("短")
    document.save(str(path))
    with pytest.raises(LoadError, match="提取"):
        load_document(path)


# --------------------------------------------------------------------------- #
# PDF（stub pypdf，避免依赖真实 PDF 样本）
# --------------------------------------------------------------------------- #
class _FakePage:
    def __init__(self, text="", fail: bool = False):
        self._text = text
        self._fail = fail

    def extract_text(self):
        if self._fail:
            raise RuntimeError("page broken")
        return self._text


class _FakeReader:
    def __init__(self, path):  # noqa: ARG002 - pypdf 只要求可调用
        self.pages = [
            _FakePage("第一页正文内容。" * 5),
            _FakePage(fail=True),
            _FakePage("第三页正文内容。" * 5),
        ]
        self.is_encrypted = False


def test_pdf_keeps_pages_and_skips_broken_page(tmp_path, monkeypatch):
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.4 fake")
    monkeypatch.setitem(sys.modules, "pypdf", types.SimpleNamespace(PdfReader=_FakeReader))

    doc = load_document(path)
    assert {block.page for block in doc.blocks} == {1, 3}
    assert any("2/3 页" in warning or "未提取到文字" in warning for warning in doc.warnings)


def test_encrypted_pdf_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.4")

    class _Encrypted:
        def __init__(self, _path):
            self.pages = []
            self.is_encrypted = True

        def decrypt(self, _password):
            return 0

    monkeypatch.setitem(sys.modules, "pypdf", types.SimpleNamespace(PdfReader=_Encrypted))
    with pytest.raises(LoadError, match="加密"):
        load_document(path)


def test_scanned_pdf_hint_mentions_ocr(tmp_path, monkeypatch):
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.4")

    class _Empty:
        def __init__(self, _path):
            self.pages = []
            self.is_encrypted = False

    monkeypatch.setitem(sys.modules, "pypdf", types.SimpleNamespace(PdfReader=_Empty))
    with pytest.raises(LoadError) as excinfo:
        load_document(path)
    assert "OCR" in str(excinfo.value)


# --------------------------------------------------------------------------- #
# 失败提示
# --------------------------------------------------------------------------- #
def test_legacy_suffixes_hint_docx(tmp_path):
    for suffix in (".doc", ".rtf"):
        path = tmp_path / f"old{suffix}"
        path.write_bytes(b"legacy")
        with pytest.raises(LoadError) as excinfo:
            load_document(path)
        assert ".docx" in str(excinfo.value)


def test_unsupported_suffix_message(tmp_path):
    path = _write(tmp_path / "x.xyz", "一些内容一些内容一些内容")
    with pytest.raises(LoadError, match="不支持的文件类型"):
        load_document(path)


def test_word_lock_file_is_skipped_with_reason(tmp_path):
    path = _write(tmp_path / "~$doc.docx", "lock")
    with pytest.raises(LoadError, match="临时锁文件"):
        load_document(path)


def test_short_text_message_contains_threshold(tmp_path):
    path = _write(tmp_path / "short.md", "太短")
    with pytest.raises(LoadError) as excinfo:
        load_document(path)
    assert "阈值" in str(excinfo.value)


def test_make_doc_id_is_stable_and_safe(tmp_path):
    from src.rag.loaders import make_doc_id

    assert make_doc_id(tmp_path / "a 项目说明.md") == "a-项目说明"
    assert make_doc_id(tmp_path / "文档.md") == "文档"
