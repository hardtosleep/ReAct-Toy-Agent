"""建立本地文档索引。

用法：
    python -m src.build_index --input examples/docs --output data/index
    python -m src.build_index --input examples/docs --output data/index --incremental
    python -m src.build_index --input examples/docs --parse-only   # 只验证解析质量
    python -m src.build_index                 # 默认读 data/docs，写 data/index

默认整体重建。``--incremental`` 按文件内容 sha256 比对，只重新解析新增或
改动过的文件，未变文件直接复用已有片段；索引 meta.json 里的 ``sources``
字段保存路径、doc_id、指纹与片段数。分块参数、BM25 参数或分词器发生变化时
拒绝增量并提示整体重建，避免同一份索引里混进两种切分口径。

``--parse-only`` 是成员 C 加的自检入口：它只跑「扫描 + 解析 + 逐文件报告」，
不起索引，用于三种格式的导入质量验收与排查（不依赖检索层是否正常）。
``--json`` 把报告输出成 JSON，便于脚本统计导入失败分布。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from .rag.chunking import DEFAULT_MAX_CHARS, DEFAULT_OVERLAP, Chunk, chunk_document
from .rag.loaders import (
    LEGACY_SUFFIXES,
    SUPPORTED_SUFFIXES,
    LoadError,
    load_document,
)
from .rag.retriever import (
    BM25_B,
    BM25_K1,
    INDEX_VERSION,
    BuildReport,
    DocIndex,
    IndexLoadError,
    tokenizer_name,
)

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


def _fingerprint(path: Path) -> str:
    """文件内容指纹：不用 mtime，复制/移动文件不会造成无谓重建。"""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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


def _attach_sources(index: DocIndex, report: BuildReport) -> None:
    """全量重建后给 meta 写入 sources 指纹，使下一次可以直接 --incremental。"""
    sources = []
    for item in report.files:
        if not item["ok"]:
            continue
        sources.append({
            "path": item["path"],
            "doc_id": item["doc_id"],
            "sha256": _fingerprint(Path(item["path"])),
            "chars": item.get("chars", 0),
            "chunks": item.get("chunks", 0),
        })
    index.meta["sources"] = sources
    index.meta["build_mode"] = "full"


def _load_old_index(output_dir: Path, max_chars: int, overlap: int):
    """读取旧索引并确认口径一致；不满足条件一律要求整体重建。"""
    meta_path = output_dir / "meta.json"
    chunks_path = output_dir / "chunks.jsonl"
    if not meta_path.exists() or not chunks_path.exists():
        raise IndexLoadError(
            f"增量更新需要已有索引（{output_dir}）。请先运行一次不带 --incremental 的整体重建"
        )
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise IndexLoadError(f"索引元数据损坏：{exc}。请重新建立索引") from exc

    if meta.get("version") != INDEX_VERSION:
        raise IndexLoadError("索引版本不匹配，请重新建立索引")
    if not meta.get("sources"):
        raise IndexLoadError(
            "旧索引缺少 sources 指纹（由本版之前的构建生成），无法判断哪些文件变化。"
            "请先运行一次不带 --incremental 的整体重建"
        )

    params = meta.get("params", {})
    expected = {
        "max_chars": max_chars,
        "overlap": overlap,
        "k1": BM25_K1,
        "b": BM25_B,
        "tokenizer": tokenizer_name(),
    }
    for key, value in expected.items():
        if params.get(key) != value:
            raise IndexLoadError(
                f"索引参数 {key} 不一致（旧 {params.get(key)} / 当前 {value}），"
                "增量会混进两种切分口径。请用当前参数整体重建"
            )

    chunks: list[Chunk] = []
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                chunks.append(Chunk.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError) as exc:
                raise IndexLoadError(f"索引片段损坏：{exc}。请重新建立索引") from exc
    return meta, chunks, params


def _build_incremental(
    input_dir: Path,
    output_dir: Path,
    max_chars: int,
    overlap: int,
) -> tuple[DocIndex, BuildReport, dict]:
    """按文件指纹增量更新索引：未变文件复用片段，变化文件重新解析与分块。

    只动 build_index 入口，不改 DocIndex / 检索层：新旧片段共用同一套
    Chunk 结构与 BM25 参数，DocIndex.load() 读到的索引格式完全不变。
    """
    if not input_dir.exists() or not input_dir.is_dir():
        raise IndexLoadError(f"文档目录不存在或不是目录：{input_dir}")

    old_meta, old_chunks, params = _load_old_index(output_dir, max_chars, overlap)
    old_by_path = {item["path"]: item for item in old_meta["sources"]}
    chunks_by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in old_chunks:
        chunks_by_doc[chunk.doc_id].append(chunk)

    # 新 doc_id 只往后递增，绝不复用已删除文档的编号，避免旧片段误挂到新文档上
    used_numbers = [
        int(item["doc_id"][1:])
        for item in old_meta["sources"]
        if item.get("doc_id", "").startswith("d") and item["doc_id"][1:].isdigit()
    ]
    next_number = max(used_numbers, default=0) + 1

    report = BuildReport()
    sources: list[dict] = []
    stats = {"reused": 0, "added": 0, "updated": 0, "removed": 0, "skipped": 0}

    for path in _discover(input_dir):
        key = str(path)
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            report.files.append({
                "path": key, "ok": False,
                "reason": f"跳过不支持的类型 {suffix or '(无扩展名)'}",
            })
            stats["skipped"] += 1
            continue

        digest = _fingerprint(path)
        old = old_by_path.get(key)
        if old and old.get("sha256") == digest and chunks_by_doc.get(old["doc_id"]):
            # 指纹相同且旧片段仍在：直接复用，不解析、不分块
            group = sorted(chunks_by_doc[old["doc_id"]], key=lambda c: c.order)
            sources.append({
                "path": key, "doc_id": old["doc_id"],
                "sha256": digest, "chars": old.get("chars", 0), "chunks": len(group),
            })
            report.files.append({
                "path": key, "ok": True, "doc_id": old["doc_id"],
                "document": group[0].document,
                "chars": old.get("chars", 0),
                "chunks": len(group), "reused": True,
            })
            stats["reused"] += 1
            continue

        try:
            doc = load_document(path)
        except LoadError as exc:
            report.files.append({"path": key, "ok": False, "reason": str(exc)})
            stats["skipped"] += 1
            # 原本已入库的文件解析失败时保留旧片段，避免一次格式错误让索引缺内容
            if old and chunks_by_doc.get(old["doc_id"]):
                group = sorted(chunks_by_doc[old["doc_id"]], key=lambda c: c.order)
                sources.append({
                    "path": key, "doc_id": old["doc_id"],
                    "sha256": old["sha256"], "chars": old.get("chars", 0),
                    "chunks": len(group),
                })
            continue

        doc.doc_id = f"d{next_number:02d}"
        next_number += 1
        chunks_by_doc[doc.doc_id] = chunk_document(doc, max_chars=max_chars, overlap=overlap)
        group = chunks_by_doc[doc.doc_id]
        sources.append({
            "path": key, "doc_id": doc.doc_id, "sha256": digest,
            "chars": doc.char_count, "chunks": len(group),
        })
        report.files.append({
            "path": key, "ok": True, "doc_id": doc.doc_id,
            "document": doc.document, "chars": doc.char_count, "chunks": len(group),
        })
        stats["updated" if old else "added"] += 1

    current_paths = {item["path"] for item in sources}
    stats["removed"] = sum(
        1 for item in old_meta["sources"] if item["path"] not in current_paths
    )

    # 只保留当前 sources 里的 doc_id，删除文件的片段自然被丢弃
    final_chunks: list[Chunk] = []
    documents = []
    for item in sources:
        group = sorted(chunks_by_doc.get(item["doc_id"], []), key=lambda c: c.order)
        final_chunks.extend(group)
        if group:
            documents.append({
                "doc_id": item["doc_id"],
                "document": group[0].document,
                "chars": sum(len(c.text) for c in group),
                "chunks": len(group),
            })

    meta = {
        "version": INDEX_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_dir": str(input_dir),
        "chunk_count": len(final_chunks),
        "doc_count": len(sources),
        "params": params,
        "documents": documents,
        "sources": sources,
        "build_mode": "incremental",
        "stats": stats,
    }
    report.chunk_count = len(final_chunks)
    report.doc_count = len(sources)
    index = DocIndex(final_chunks, meta=meta, k1=params.get("k1", BM25_K1),
                     b=params.get("b", BM25_B))
    return index, report, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导入本地文档并建立 BM25 检索索引")
    parser.add_argument("--input", "-i", default="data/docs", help="文档目录（递归扫描子目录）")
    parser.add_argument("--output", "-o", default="data/index", help="索引输出目录")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_MAX_CHARS, help="单片段最大字符数")
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help="相邻片段重叠字符数")
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="按文件内容指纹只重建新增/改动过的文档（需先用本版整体重建一次）",
    )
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
    stats: dict | None = None
    try:
        if args.incremental:
            index, report, stats = _build_incremental(
                input_dir, output_dir, args.chunk_size, args.overlap
            )
        else:
            index, report = DocIndex.build(
                input_dir, max_chars=args.chunk_size, overlap=args.overlap
            )
            _attach_sources(index, report)
    except IndexLoadError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    total = len(report.files)
    # --json 模式下把逐文件明细送去 stderr，stdout 只留纯 JSON，便于脚本解析
    stream = sys.stderr if args.as_json else sys.stdout
    for number, item in enumerate(report.files, 1):
        name = Path(item["path"]).name
        if item["ok"]:
            tag = "复用" if item.get("reused") else "OK  "
            print(
                f"[{number}/{total}] {tag} {name}   "
                f"{item.get('chars', 0)} 字 / {item.get('chunks', 0)} 片段",
                file=stream,
            )
        else:
            print(f"[{number}/{total}] 跳过 {name}   {item['reason']}", file=stream)

    failures = report.failures
    if not report.ok:
        print("\n没有成功导入任何文档，索引未更新。请检查 --input 目录与文件格式。", file=sys.stderr)
        return 1

    index.save(output_dir)

    if args.as_json:
        print(json.dumps({
            "mode": "incremental" if args.incremental else "build",
            "input": str(input_dir),
            "output": str(output_dir),
            "doc_count": report.doc_count,
            "chunk_count": report.chunk_count,
            "stats": stats,
            "files": report.files,
        }, ensure_ascii=False, indent=2))
    else:
        print(
            f"\n已建立索引：{report.doc_count} 个文档 / {report.chunk_count} 个片段 → {output_dir}"
        )
        if stats:
            print(
                "增量统计：复用 {reused} / 新增 {added} / 更新 {updated} / "
                "移除 {removed} / 跳过 {skipped}".format(**stats)
            )
        if failures:
            print(f"有 {len(failures)} 个文件未导入，原因见上方逐文件输出。", file=sys.stderr)
        if args.incremental:
            print("提示：不带 --incremental 运行时仍为整体重建，可用来重置全部 doc_id。")
        else:
            print("提示：源文件增删改后重新运行本命令；加 --incremental 只重建变化的文件。")
        print(f"提示：索引目录 {output_dir} 默认不纳入版本库（见 .gitignore）。")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
