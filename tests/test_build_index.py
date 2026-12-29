"""索引构建入口单测（成员 C）：--parse-only、--json、退出码与逐文件报告。"""
import json

import pytest

from src.build_index import main


@pytest.fixture()
def docs(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.md").write_text("# 标题\n\n正文内容足够长，可以通过最小字符数检查。\n", encoding="utf-8")
    (root / "b.txt").write_text(
        "纯文本内容也足够长了，需要多写几个字才能通过最小字符数阈值检查。\n", encoding="utf-8"
    )
    (root / "old.doc").write_bytes(b"legacy")
    (root / "skip.xlsx").write_bytes(b"fake")
    (root / "~$a.docx").write_text("lock", encoding="utf-8")
    return root


def test_parse_only_reports_each_file(docs, tmp_path, capsys):
    code = main(["--input", str(docs), "--output", str(tmp_path / "idx"), "--parse-only"])
    out = capsys.readouterr().out

    assert code == 0
    assert "仅解析模式" in out
    assert "a.md" in out and "b.txt" in out
    assert "old.doc" in out and "跳过" in out
    assert "skip.xlsx" in out
    assert not (tmp_path / "idx").exists(), "仅解析不应创建索引目录"


def test_parse_only_json_is_machine_readable(docs, tmp_path, capsys):
    code = main(["--input", str(docs), "--parse-only", "--json"])
    report = json.loads(capsys.readouterr().out)

    assert code == 0
    assert report["mode"] == "parse-only"
    assert report["ok_count"] == 2
    assert report["failed_count"] == 2
    names = [item["document"] for item in report["files"] if item["ok"]]
    assert names == ["a.md", "b.txt"]


def test_parse_only_missing_dir_exits_2(tmp_path, capsys):
    code = main(["--input", str(tmp_path / "nope"), "--parse-only"])
    assert code == 2
    assert "不存在" in capsys.readouterr().err


def test_parse_only_all_failed_exits_1(tmp_path, capsys):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "old.doc").write_bytes(b"legacy")
    code = main(["--input", str(root), "--parse-only"])
    assert code == 1
    assert "没有成功解析任何文档" in capsys.readouterr().err


def test_full_build_writes_index(docs, tmp_path, capsys):
    output = tmp_path / "idx"
    code = main(["--input", str(docs), "-o", str(output), "--chunk-size", "200", "--overlap", "20"])
    out = capsys.readouterr().out

    assert code == 0
    assert "已建立索引" in out
    assert (output / "chunks.jsonl").exists()
    meta = json.loads((output / "meta.json").read_text(encoding="utf-8"))
    assert meta["doc_count"] == 2
    assert meta["params"]["max_chars"] == 200


def test_full_build_json_output(docs, tmp_path, capsys):
    output = tmp_path / "idx"
    code = main(["--input", str(docs), "-o", str(output), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert report["mode"] == "build"
    assert report["doc_count"] == 2
    assert report["chunk_count"] > 0


# ---- 增量构建（成员 C 第 2 周遗留项）----

def _meta(output):
    return json.loads((output / "meta.json").read_text(encoding="utf-8"))


def _chunks(output):
    return [
        json.loads(line)
        for line in (output / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_full_build_writes_fingerprints(docs, tmp_path, capsys):
    output = tmp_path / "idx"
    assert main(["--input", str(docs), "-o", str(output)]) == 0
    meta = _meta(output)
    assert meta["build_mode"] == "full"
    assert len(meta["sources"]) == 2
    for item in meta["sources"]:
        assert len(item["sha256"]) == 64
        assert item["doc_id"].startswith("d")
    capsys.readouterr()


def test_incremental_no_change_reuses_everything(docs, tmp_path, capsys):
    output = tmp_path / "idx"
    assert main(["--input", str(docs), "-o", str(output)]) == 0
    before = _chunks(output)
    capsys.readouterr()

    code = main(["--input", str(docs), "-o", str(output), "--incremental"])
    out = capsys.readouterr().out
    assert code == 0
    assert "复用 2 / 新增 0 / 更新 0 / 移除 0" in out
    assert _chunks(output) == before
    assert _meta(output)["stats"]["reused"] == 2


def test_incremental_rebuilds_only_changed_file(docs, tmp_path, capsys):
    output = tmp_path / "idx"
    assert main(["--input", str(docs), "-o", str(output)]) == 0
    old_meta = _meta(output)
    unchanged = next(s for s in old_meta["sources"] if s["path"].endswith("b.txt"))
    (docs / "a.md").write_text(
        "# 标题\n\n增量索引专用关键词：鸢尾花协议。正文内容足够长，可以通过检查。\n",
        encoding="utf-8",
    )
    capsys.readouterr()

    assert main(["--input", str(docs), "-o", str(output), "--incremental"]) == 0
    meta = _meta(output)
    assert meta["stats"]["reused"] == 1 and meta["stats"]["updated"] == 1
    assert meta["build_mode"] == "incremental"
    kept = next(s for s in meta["sources"] if s["path"] == unchanged["path"])
    assert kept["doc_id"] == unchanged["doc_id"] and kept["sha256"] == unchanged["sha256"]
    texts = [c["text"] for c in _chunks(output)]
    assert any("鸢尾花协议" in t for t in texts)
    capsys.readouterr()


def test_incremental_handles_add_and_remove(docs, tmp_path, capsys):
    output = tmp_path / "idx"
    assert main(["--input", str(docs), "-o", str(output)]) == 0
    (docs / "b.txt").unlink()
    (docs / "c.md").write_text(
        "# 新增文档\n\n删除与新增应由指纹比对驱动，正文长度需要足够。\n", encoding="utf-8"
    )
    capsys.readouterr()

    assert main(["--input", str(docs), "-o", str(output), "--incremental"]) == 0
    meta = _meta(output)
    assert meta["stats"]["added"] == 1 and meta["stats"]["removed"] == 1
    assert meta["stats"]["reused"] == 1
    assert meta["doc_count"] == 2
    paths = {s["path"] for s in meta["sources"]}
    assert not any(p.endswith("b.txt") for p in paths)
    assert not any("纯文本内容也足够长" in c["text"] for c in _chunks(output))
    assert any("删除与新增" in c["text"] for c in _chunks(output))
    # 新编号不复用已删除文档的编号
    assert len({s["doc_id"] for s in meta["sources"]}) == 2
    capsys.readouterr()


def test_incremental_index_is_loadable(docs, tmp_path, capsys):
    from src.rag.retriever import DocIndex

    output = tmp_path / "idx"
    assert main(["--input", str(docs), "-o", str(output)]) == 0
    (docs / "d.md").write_text("# 补充\n\n加载兼容性验证用的短文档内容需要足够长。\n", encoding="utf-8")
    assert main(["--input", str(docs), "-o", str(output), "--incremental"]) == 0
    index = DocIndex.load(output)
    assert len(index) == _meta(output)["chunk_count"] > 0
    assert index.search("鸢尾花协议") or index.search("加载兼容性")
    capsys.readouterr()


def test_incremental_rejects_changed_params(docs, tmp_path, capsys):
    output = tmp_path / "idx"
    assert main(["--input", str(docs), "-o", str(output), "--chunk-size", "200"]) == 0
    capsys.readouterr()
    code = main(["--input", str(docs), "-o", str(output), "--incremental", "--chunk-size", "300"])
    assert code == 2
    assert "参数" in capsys.readouterr().err


def test_incremental_requires_existing_index(docs, tmp_path, capsys):
    code = main(["--input", str(docs), "-o", str(tmp_path / "nope"), "--incremental"])
    assert code == 2
    assert "整体重建" in capsys.readouterr().err


def test_incremental_json_reports_stats(docs, tmp_path, capsys):
    output = tmp_path / "idx"
    assert main(["--input", str(docs), "-o", str(output)]) == 0
    (docs / "e.md").write_text("# 追加\n\nJSON 报告里的增量统计字段需要被验证。\n", encoding="utf-8")
    capsys.readouterr()
    code = main(["--input", str(docs), "-o", str(output), "--incremental", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert report["mode"] == "incremental"
    assert report["stats"]["added"] == 1
