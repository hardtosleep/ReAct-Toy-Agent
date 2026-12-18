"""建立本地文档索引。

用法：
    python -m src.build_index --input examples/docs --output data/index
    python -m src.build_index --input examples/docs --parse-only   # 只验证解析质量
    python -m src.build_index                 # 默认读 data/docs，写 data/index

第一版每次整体重建，不做增量更新。源文件增删改之后必须重建索引，
这一点在 README 与命令输出的结尾都会提示。

``--parse-only`` 是成员 C 加的自检入口：它只跑「扫描 + 解析 + 逐文件报告」，
不起索引，用于三种格式的导入质量验收与排查（不依赖检索层是否正常）。
``--json`` 把报告输出成 JSON，便于脚本统计导入失败分布。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .rag.chunking import DEFAULT_MAX_CHARS, DEFAULT_OVERLAP
from .rag.loaders import (
    LEGACY_SUFFIXES,
    SUPPORTED_SUFFIXES,
    LoadError,
    load_document,
)
from .rag.retriever import DocIndex, IndexLoadError

# 扫描时跳过的目录：版本库、虚拟环境、缓存与本地工具链
SKIP_DIRS = {"__pycache__", ".git", ".venv", "venv", "node_modules", ".idea", ".vscode", ".pytest_cache"}


def _discover(root: Path) -> list[Path]:
    """递归扫描待导入文件：跳过隐藏目录、缓存与 Word 锁文件。"""
    found: list[Path] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        parts = path.relative_to(root).parts
        if any(part.startswith(".") or part in SKIP_DIRS for part in parts[:-1]):
            continue
        if path.name.startswith("~$"):
            continue
        found.append(path)
    return found


def _parse_only(root: Path, as_json: bool) -> int:
    """只解析并逐文件报告，不建立索引。"""
    if not root.exists():
        print(f"错误：文档目录不存在：{root}", file=sys.stderr)
        return 2
    if not root.is_dir():
        print(f"错误：不是目录：{root}", file=sys.stderr)
        return 2

    files = _discover(root)
    entries: list[dict] = []
    for path in files:
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES and suffix not in LEGACY_SUFFIXES:
            entries.append({
                "path": str(path),
                "ok": False,
                "reason": f"跳过不支持的类型 {suffix or '(无扩展名)'}",
            })
            continue
        try:
            doc = load_document(path)
        except LoadError as exc:
            entries.append({"path": str(path), "ok": False, "reason": str(exc)})
            continue
        entries.append({
            "path": str(path),
            "ok": True,
            "document": doc.document,
            "chars": doc.char_count,
            "blocks": len(doc.blocks),
            "sections": len({b.section for b in doc.blocks if b.section}),
            "warnings": list(doc.warnings),
        })

    ok_count = sum(1 for item in entries if item["ok"])
    report = {
        "mode": "parse-only",
        "input": str(root),
        "total": len(entries),
        "ok_count": ok_count,
        "failed_count": len(entries) - ok_count,
        "files": entries,
    }

    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"仅解析模式：扫描 {len(entries)} 个文件（{root}）\n")
        for number, item in enumerate(entries, 1):
            name = Path(item["path"]).name
            if item["ok"]:
                print(
                    f"[{number}/{len(entries)}] OK   {name}   "
                    f"{item['chars']} 字 / {item['blocks']} 块 / {item['sections']} 章节"
                )
                for warning in item["warnings"]:
                    print(f"                提示：{warning}")
            else:
                print(f"[{number}/{len(entries)}] 跳过 {name}   {item['reason']}")
        print(f"\n共解析 {ok_count} 份文档，{len(entries) - ok_count} 个文件被跳过；未建立索引（--parse-only）。")
        print("提示：去掉 --parse-only 即按上面的文件建立索引。")

    if ok_count == 0:
        print("\n没有成功解析任何文档，请检查 --input 目录与文件格式。", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导入本地文档并建立 BM25 检索索引")
    parser.add_argument("--input", "-i", default="data/docs", help="文档目录（递归扫描子目录）")
    parser.add_argument("--output", "-o", default="data/index", help="索引输出目录")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_MAX_CHARS, help="单片段最大字符数")
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help="相邻片段重叠字符数")
    parser.add_argument(
        "--parse-only",
        action="store_true",
        help="只解析并逐文件报告，不建立索引（验证三种格式的导入质量）",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 输出报告")
    args = parser.parse_args(argv)

    input_dir = Path(args.input)
    if args.parse_only:
        return _parse_only(input_dir, args.as_json)

    output_dir = Path(args.output)
    try:
        index, report = DocIndex.build(
            input_dir, max_chars=args.chunk_size, overlap=args.overlap
        )
    except IndexLoadError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    total = len(report.files)
    # --json 模式下把逐文件明细送去 stderr，stdout 只留纯 JSON，便于脚本解析
    stream = sys.stderr if args.as_json else sys.stdout
    for number, item in enumerate(report.files, 1):
        name = Path(item["path"]).name
        if item["ok"]:
            print(
                f"[{number}/{total}] OK   {name}   {item.get('chars', 0)} 字 / {item.get('chunks', 0)} 片段",
                file=stream,
            )
        else:
            print(f"[{number}/{total}] 跳过 {name}   {item['reason']}", file=stream)

    failures = report.failures
    if not report.ok:
        print("\n没有成功导入任何文档，索引未建立。请检查 --input 目录与文件格式。", file=sys.stderr)
        return 1

    index.save(output_dir)

    if args.as_json:
        print(json.dumps({
            "mode": "build",
            "input": str(input_dir),
            "output": str(output_dir),
            "doc_count": report.doc_count,
            "chunk_count": report.chunk_count,
            "files": report.files,
        }, ensure_ascii=False, indent=2))
    else:
        print(
            f"\n已建立索引：{report.doc_count} 个文档 / {report.chunk_count} 个片段 → {output_dir}"
        )
        if failures:
            print(f"有 {len(failures)} 个文件未导入，原因见上方逐文件输出。", file=sys.stderr)
        print(
            "提示：源文件增删改后必须重新运行本命令；第一版不支持增量更新。\n"
            f"提示：索引目录 {output_dir} 默认不纳入版本库（见 .gitignore）。"
        )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
