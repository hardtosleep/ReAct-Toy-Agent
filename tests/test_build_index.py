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
