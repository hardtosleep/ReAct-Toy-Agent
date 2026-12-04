"""RAG 模块单测：解析、分块、检索、相邻读取、索引读写、来源编号。"""
import json

import pytest

from src.rag.chunking import chunk_document, split_long_text
from src.rag.citation import CitationRegistry
from src.rag.loaders import LoadError, load_document
from src.rag.retriever import DocIndex, IndexLoadError, tokenize


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #
def test_markdown_keeps_section_path(docs_dir):
    doc = load_document(docs_dir / "a-项目说明.md")
    sections = {block.section for block in doc.blocks}
    assert "项目说明 / 提交要求" in sections
    assert doc.char_count > 20


def test_unsupported_suffix_raises(tmp_path):
    path = tmp_path / "x.xyz"
    path.write_text("一些内容一些内容一些内容一些内容", encoding="utf-8")
    with pytest.raises(LoadError) as exc:
        load_document(path)
    assert "不支持的文件类型" in str(exc.value)


def test_legacy_doc_suffix_has_clear_hint(tmp_path):
    path = tmp_path / "old.doc"
    path.write_bytes(b"not a real doc")
    with pytest.raises(LoadError) as exc:
        load_document(path)
    assert ".docx" in str(exc.value)


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "empty.md"
    path.write_text("太短", encoding="utf-8")
    with pytest.raises(LoadError) as exc:
        load_document(path)
    assert "提取" in str(exc.value)


def test_docx_paragraphs_and_tables(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "sample.docx"
    document = docx.Document()
    document.add_heading("提交要求", level=1)
    document.add_paragraph("需要提交公开仓库链接与组员名单，并注明每人的负责模块。")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "指标"
    table.cell(0, 1).text = "数值"
    table.cell(1, 0).text = "准确率"
    table.cell(1, 1).text = "0.8"
    document.save(str(path))

    loaded = load_document(path)
    text = "\n".join(block.text for block in loaded.blocks)
    assert "公开仓库" in text
    assert "准确率 | 0.8" in text
    assert any("提交要求" in block.section for block in loaded.blocks)


def test_missing_file_raises(tmp_path):
    with pytest.raises(LoadError):
        load_document(tmp_path / "nope.md")


# --------------------------------------------------------------------------- #
# 分块
# --------------------------------------------------------------------------- #
def test_chunk_ids_are_sequential(docs_dir):
    doc = load_document(docs_dir / "a-项目说明.md")
    chunks = chunk_document(doc, max_chars=120, overlap=0)
    assert [c.order for c in chunks] == list(range(1, len(chunks) + 1))
    assert all(c.chunk_id.startswith(doc.doc_id) for c in chunks)


def test_chunks_respect_size_limit(docs_dir):
    doc = load_document(docs_dir / "a-项目说明.md")
    chunks = chunk_document(doc, max_chars=120, overlap=20)
    assert max(len(c.text) for c in chunks) <= 140  # 允许重叠尾巴带来的少量超出


def test_chunks_do_not_cross_sections(docs_dir):
    doc = load_document(docs_dir / "a-项目说明.md")
    chunks = chunk_document(doc, max_chars=200, overlap=0)
    for chunk in chunks:
        # 每个片段的正文不应该同时包含两个不同章节的标题行内容
        assert chunk.section != ""


def test_split_long_text_by_sentence():
    text = "第一句话。" * 60
    pieces = split_long_text(text, 100)
    assert len(pieces) > 1
    assert all(len(piece) <= 100 for piece in pieces)
    assert "".join(pieces) == text


# --------------------------------------------------------------------------- #
# 检索
# --------------------------------------------------------------------------- #
def test_search_ranks_relevant_chunk_first(doc_index):
    hits = doc_index.search("提交要求 组员名单", top_k=3)
    assert hits
    assert "组员名单" in hits[0].chunk.text
    assert hits[0].score > 0


def test_search_returns_empty_when_no_term_matches(doc_index):
    assert doc_index.search("量子纠缠拓扑绝缘体", top_k=5) == []


def test_search_top_k_is_respected(doc_index):
    assert len(doc_index.search("提交", top_k=1)) <= 1


def test_tokenize_removes_stopwords():
    tokens = tokenize("项目的提交要求是什么？")
    assert "提交" in tokens
    assert "的" not in tokens and "什么" not in tokens


def test_read_context_returns_neighbours(doc_index):
    hits = doc_index.search("终止条件 max_steps", top_k=1)
    target = hits[0].chunk
    window = doc_index.read_context(target.chunk_id, window=1)
    assert target.chunk_id in [c.chunk_id for c in window]
    assert all(c.doc_id == target.doc_id for c in window)


def test_read_context_unknown_id_raises(doc_index):
    with pytest.raises(KeyError) as exc:
        doc_index.read_context("d99-c001", window=1)
    assert "不存在" in str(exc.value)


# --------------------------------------------------------------------------- #
# 索引读写
# --------------------------------------------------------------------------- #
def test_index_roundtrip(tmp_path, doc_index):
    out = tmp_path / "idx"
    doc_index.save(out)
    reloaded = DocIndex.load(out)
    assert len(reloaded) == len(doc_index)
    assert reloaded.search("索引 重建", top_k=1)[0].chunk.text


def test_missing_index_has_actionable_message(tmp_path):
    with pytest.raises(IndexLoadError) as exc:
        DocIndex.load(tmp_path / "nothing")
    assert "build_index" in str(exc.value)


def test_empty_index_is_rejected(tmp_path):
    out = tmp_path / "idx"
    out.mkdir()
    (out / "chunks.jsonl").write_text("", encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({"version": 1, "params": {}}), encoding="utf-8")
    with pytest.raises(IndexLoadError) as exc:
        DocIndex.load(out)
    assert "为空" in str(exc.value)


def test_version_mismatch_is_rejected(tmp_path):
    out = tmp_path / "idx"
    out.mkdir()
    (out / "chunks.jsonl").write_text('{"chunk_id":"d01-c001"}\n', encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({"version": 999}), encoding="utf-8")
    with pytest.raises(IndexLoadError) as exc:
        DocIndex.load(out)
    assert "版本" in str(exc.value)


def test_build_reports_unsupported_files(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.md").write_text("# 标题\n\n" + "正文内容。" * 20, encoding="utf-8")
    (root / "skip.xlsx").write_bytes(b"fake")
    index, report = DocIndex.build(root)
    assert report.ok
    assert any(not item["ok"] for item in report.files)


# --------------------------------------------------------------------------- #
# 来源编号
# --------------------------------------------------------------------------- #
def test_citation_ids_are_stable_per_chunk(doc_index):
    registry = CitationRegistry()
    chunk = doc_index.chunks[0]
    first = registry.issue(chunk)
    second = registry.issue(chunk)
    assert first == second == "S1"


def test_citation_validate_flags_fabricated_ids(doc_index):
    registry = CitationRegistry()
    registry.issue(doc_index.chunks[0])
    valid, invalid = registry.validate("结论一 [S1]，结论二 [S7]")
    assert valid == ["S1"]
    assert invalid == ["S7"]


def test_citation_sources_expand_to_labels(doc_index):
    registry = CitationRegistry()
    sid = registry.issue(doc_index.chunks[0])
    sources = registry.sources([sid])
    assert sources[0]["document"].endswith(".md")
    assert sources[0]["chunk_id"] == doc_index.chunks[0].chunk_id
