"""解析输出与分块/检索之间的集成回归。"""
import json
import sys
import types
from pathlib import Path

import pytest

from src.rag.chunking import chunk_document
from src.rag.loaders import load_document
from src.rag.retriever import DocIndex
from src.retrieval_eval import map_evidence, run_matrix

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("overlap", [0, 80])
def test_pdf_chunks_never_mix_pages_or_carry_overlap(tmp_path, monkeypatch, overlap):
    path = tmp_path / "pages.pdf"
    path.write_bytes(b"%PDF-1.4 test")

    class Page:
        def __init__(self, text):
            self.text = text

        def extract_text(self):
            return self.text

    class Reader:
        is_encrypted = False

        def __init__(self, _path):
            self.pages = [Page("第一页证据：账户甲负责登记。" * 2), Page("第二页证据：账户乙负责复核。" * 2)]

    monkeypatch.setitem(sys.modules, "pypdf", types.SimpleNamespace(PdfReader=Reader))
    doc = load_document(path)
    chunks = chunk_document(doc, max_chars=500, overlap=overlap)
    assert len(chunks) == 2
    assert [(c.page, "第一页证据" in c.text, "第二页证据" in c.text) for c in chunks] == [
        (1, True, False), (2, False, True)
    ]
    assert chunks[0].chunk_id != chunks[1].chunk_id


def test_nested_markdown_sections_survive_retrieval(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text("# 手册\n\n## 导入\n\n### 编码\n\n编码检查口令为青竹。正文需要保留完整章节路径。\n\n"
                    "```python\n# 代码注释不是标题\nprint('青竹')\n```\n\n"
                    "## 输出\n\n输出检查口令为红枫，属于另一章节。\n", encoding="utf-8")
    index, report = DocIndex.build(tmp_path)
    assert report.ok
    hits = index.search("编码 青竹", top_k=1)
    assert hits[0].chunk.section == "手册 / 导入 / 编码"
    assert "代码注释不是标题" not in hits[0].chunk.section
    assert all(not ("青竹" in c.text and "红枫" in c.text) for c in index.chunks)


def test_docx_table_evidence_is_searchable_with_section(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "table.docx"
    doc = docx.Document()
    doc.add_heading("导入验收", level=1)
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "检查项"
    table.cell(0, 1).text = "验收要求"
    table.cell(1, 0).text = "紫杉检查"
    table.cell(1, 1).text = "章节和正文都需要完整保留"
    doc.save(path)
    index, report = DocIndex.build(tmp_path)
    assert report.ok
    hit = index.search("紫杉检查", top_k=1)[0]
    assert hit.chunk.section == "导入验收"
    assert "紫杉检查 | 章节和正文都需要完整保留" in hit.chunk.text


def test_candidate_questions_map_and_multi_questions_span_documents():
    folder = ROOT / "eval/candidates/retrieval"
    result = run_matrix(ROOT / "examples/docs", folder / "questions.jsonl", folder / "gold.jsonl")
    questions = [json.loads(line) for line in (folder / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(q["category"] == "doc_single" for q in questions) == 4
    assert sum(q["category"] == "doc_multi" for q in questions) == 4
    for config in result["configurations"]:
        assert len(config["cases"]) == 8
        for case in config["cases"]:
            assert all(item["chunk_ids"] for item in case["evidence"])
            if case["id"] in {"B05", "B06", "B07", "B08"}:
                assert len({e["document"] for e in case["evidence"]}) == 2


def test_long_fixture_exercises_size_overlap_and_section_boundaries():
    folder = ROOT / "eval/fixtures/retrieval"
    result = run_matrix(folder / "docs", folder / "questions.jsonl", folder / "gold.jsonl")
    signatures = {(c["chunk_size"], c["overlap"]): c["chunk_signature"] for c in result["configurations"]}
    assert signatures[(300, 0)] != signatures[(800, 0)]
    assert signatures[(300, 0)] != signatures[(300, 80)]
    for size, overlap in signatures:
        index, _ = DocIndex.build(folder / "docs", max_chars=size, overlap=overlap)
        assert all(not ("独立乙" in c.text and "青松批次" in c.text) for c in index.chunks)
        assert map_evidence(index, [{"document": "boundary.md", "quote": "本节的验收代号为独立乙。"}])
