"""建立本地文档索引。

用法：
    python -m src.build_index --input examples/docs --output data/index
    python -m src.build_index                 # 默认读 data/docs，写 data/index

第一版每次整体重建，不做增量更新。源文件增删改之后必须重建索引，
这一点在 README 与命令输出的结尾都会提示。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .rag.chunking import DEFAULT_MAX_CHARS, DEFAULT_OVERLAP
from .rag.retriever import DocIndex, IndexLoadError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导入本地文档并建立 BM25 检索索引")
    parser.add_argument("--input", default="data/docs", help="文档目录（递归扫描子目录）")
    parser.add_argument("--output", default="data/index", help="索引输出目录")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_MAX_CHARS, help="单片段最大字符数")
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help="相邻片段重叠字符数")
    args = parser.parse_args(argv)

    try:
        index, report = DocIndex.build(
            args.input, max_chars=args.chunk_size, overlap=args.overlap
        )
    except IndexLoadError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    total = len(report.files)
    for number, item in enumerate(report.files, 1):
        name = Path(item["path"]).name
        if item["ok"]:
            print(f"[{number}/{total}] OK   {name}   {item.get('chars', 0)} 字 / {item.get('chunks', 0)} 片段")
        else:
            print(f"[{number}/{total}] 跳过 {name}   {item['reason']}")

    failures = report.failures
    if not report.ok:
        print("\n没有成功导入任何文档，索引未建立。请检查 --input 目录与文件格式。", file=sys.stderr)
        return 1

    args_output = Path(args.output)
    index.save(args_output)

    print(
        f"\n已建立索引：{report.doc_count} 个文档 / {report.chunk_count} 个片段 → {args_output}"
    )
    if failures:
        print(f"有 {len(failures)} 个文件未导入，原因见上方逐文件输出。", file=sys.stderr)
    print(
        "提示：源文件增删改后必须重新运行本命令；第一版不支持增量更新。\n"
        f"提示：索引目录 {args_output} 默认不纳入版本库（见 .gitignore）。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
