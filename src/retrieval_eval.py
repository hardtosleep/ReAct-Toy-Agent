"""不调用 LLM 的六组分块评测：python -m src.retrieval_eval。"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .rag.retriever import DocIndex, IndexLoadError

CONFIGS = [(size, overlap) for size in (300, 500, 800) for overlap in (0, 80)]
ROOT = Path(__file__).resolve().parent.parent
TARGET_QUESTIONS = 20


def package_versions() -> dict[str, str]:
    packages = {}
    for name in ("jieba", "pytest", "openai", "python-dotenv", "jsonschema", "python-docx", "pypdf"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "not-installed"
    return packages


def read_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    ids = [row["id"] for row in rows]
    if not rows or len(ids) != len(set(ids)):
        raise ValueError(f"{path}: 输入不能为空，题目 ID 不能重复")
    return rows


def map_evidence(index: DocIndex, evidence: list[dict]) -> list[list[str]]:
    """每个原文证据可由多个重叠 chunk 支持；每组索引重新映射。"""
    if not evidence:
        raise ValueError("每题必须至少标注一条原文证据")
    groups = []
    for item in evidence:
        quote = item["quote"]
        if not isinstance(quote, str) or not quote.strip():
            raise ValueError("证据 quote 不能为空")
        # 文件名在当前索引必须唯一，否则仅凭 document 无法确定来源。
        candidates = [c for c in index.chunks if c.document == item["document"]]
        if len({c.doc_id for c in candidates}) > 1:
            raise ValueError(f"文档名不唯一：{item['document']}")
        ids = [c.chunk_id for c in candidates if quote in c.text]
        if not ids:
            raise ValueError(f"证据无法映射到完整片段，请检查资料或拆短证据：{item}")
        groups.append(ids)
    return groups


def score_ranking(ranked_ids: list[str], evidence_groups: list[list[str]], k: int = 3) -> dict:
    relevant = set().union(*(set(group) for group in evidence_groups))
    top = set(ranked_ids[:k])
    first = next((rank for rank, cid in enumerate(ranked_ids, 1) if cid in relevant), None)
    return {
        "recall_at_3": len(top & relevant) / len(relevant),
        "evidence_coverage_at_3": sum(bool(top & set(group)) for group in evidence_groups) / len(evidence_groups),
        "reciprocal_rank": 1 / first if first else 0.0,
        "first_rank": first,
    }


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_matrix(docs: Path, dataset: Path, gold: Path) -> dict:
    questions = {row["id"]: row for row in read_rows(dataset)}
    annotations = read_rows(gold)
    for row in annotations:
        question = questions.get(row["id"])
        if question is None or question["category"] not in {"doc_single", "doc_multi"}:
            raise ValueError(f"{row['id']}: gold 必须对应题集中的有答案文档题")
    covered = {row["id"] for row in annotations}
    missing = [qid for qid, q in questions.items() if q["category"] in {"doc_single", "doc_multi"} and qid not in covered]
    if missing:
        raise ValueError(f"有答案文档题缺少 gold：{', '.join(missing)}")

    configurations = []
    for size, overlap in CONFIGS:
        index, report = DocIndex.build(docs, max_chars=size, overlap=overlap)
        if not report.ok or report.failures:
            raise ValueError(f"资料必须完整导入：{report.files}")
        cases = []
        for annotation in annotations:
            question = questions[annotation["id"]]
            groups = map_evidence(index, annotation["evidence"])
            # 检索全部正分结果，让 MRR 与平均排名不受 top-3 截断影响。
            hits = index.search(question["question"], top_k=len(index))
            metrics = score_ranking([h.chunk.chunk_id for h in hits], groups)
            cases.append({
                "id": annotation["id"], "question": question["question"],
                "note": annotation.get("note", ""),
                "evidence": [dict(item, chunk_ids=ids) for item, ids in zip(annotation["evidence"], groups)],
                "gold_chunk_ids": sorted(set().union(*(set(g) for g in groups))),
                "hits": [hit.to_dict() for hit in hits], **metrics,
            })
        ranks = [case["first_rank"] for case in cases if case["first_rank"] is not None]
        configurations.append({
            "chunk_size": size, "overlap": overlap, "chunk_count": len(index),
            "params": index.meta["params"],
            "chunk_signature": hashlib.sha256(json.dumps([c.to_dict() for c in index.chunks], ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
            "recall_at_3": statistics.mean(c["recall_at_3"] for c in cases),
            "evidence_coverage_at_3": statistics.mean(c["evidence_coverage_at_3"] for c in cases),
            "mrr": statistics.mean(c["reciprocal_rank"] for c in cases),
            "mean_first_rank": statistics.mean(ranks) if ranks else None,
            "unmatched": len(cases) - len(ranks), "cases": cases,
        })
    source_files = sorted(p for p in docs.rglob("*") if p.is_file())
    code_files = [Path(__file__), *sorted((Path(__file__).parent / "rag").glob("*.py"))]
    official = (
        len(annotations) == TARGET_QUESTIONS
        and docs.resolve() == ROOT / "examples/docs"
        and dataset.resolve() == ROOT / "eval/dataset.jsonl"
        and gold.resolve() == ROOT / "eval/retrieval_gold.jsonl"
    )
    return {
        "status": "official" if official else "pilot",
        "question_count": len(annotations), "target_question_count": TARGET_QUESTIONS,
        "python": platform.python_version(),
        "packages": package_versions(),
        "dataset_sha256": fingerprint(dataset), "gold_sha256": fingerprint(gold),
        "sources_sha256": {p.relative_to(docs).as_posix(): fingerprint(p) for p in source_files},
        "code_sha256": {p.name: fingerprint(p) for p in code_files},
        "configurations": configurations,
    }


def render_report(result: dict) -> str:
    official = result["status"] == "official"
    count = result["question_count"]
    lines = [
        "# 离线分块与检索评测报告" if official else "# B：离线分块与检索试跑报告", "",
        f"本次 CP4 评测覆盖正式题集的全部 {count} 道有答案文档题。" if official
        else f"本次试跑包含 {count} 道有答案文档题，结果与正式 CP4 评测分开统计。",
        "全程直接调用 BM25，不调用 LLM，也不使用 mock 生成答案。", "",
        f"实验配置：Python {result['python']}；分词器 {result['configurations'][0]['params']['tokenizer']}（jieba 包版本 {result['packages']['jieba']}）；BM25 k1=1.5、b=0.75。",
        "保留现有标题重复入索引策略，六组只改变分块长度与重叠。", "",
        "| chunk_size | overlap | 片段数 | Recall@3 | 证据覆盖@3 | MRR | 平均首命中排名 | 未命中题数 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for config in result["configurations"]:
        rank = config["mean_first_rank"]
        lines.append(f"| {config['chunk_size']} | {config['overlap']} | {config['chunk_count']} | {config['recall_at_3']:.4f} | {config['evidence_coverage_at_3']:.4f} | {config['mrr']:.4f} | {rank if rank is not None else '—'} | {config['unmatched']} |")
    lines += ["", "## 指标口径", "",
        "- 每题的 gold chunk 是包含至少一条完整标注证据的片段集合；每组参数单独映射。",
        "- Recall@3 = 前三名中的 gold chunk 数 / 该题全部 gold chunk 数，再按题取平均。重叠会增加相关片段数，因此另报证据覆盖率。",
        "- 证据覆盖@3 = 前三名覆盖的证据条数 / 全部证据条数，再按题取平均。同一证据出现在多个片段时只计一次。",
        "- MRR 在全部正分检索结果中找第一个 gold，取排名倒数再按题平均；完全未命中记 0。",
        "- 平均首命中排名只统计命中题，同时报告未命中数；不是只在 top-3 内统计。",
        "- 无答案题不参与这些指标；本脚本不评估答案正确率、来源忠实性或多轮工具决策。", "",
        "## 分块是否真的变化", "",
    ]
    signatures = {config["chunk_signature"] for config in result["configurations"]}
    lines.append(f"六组得到 {len(signatures)} 种不同的片段内容与编号组合（不只比较片段数）。")
    if len(signatures) == 1:
        lines.append("当前资料按章节切分后均可容纳于最小长度，六组实际分块一致。这不能证明 300/500/800 或 overlap 的优劣。")
    lines += ["", "## 暂定结论与后续", "",
        "暂时保留默认 500/80，不据小样本修改生产检索策略；这不是证明默认参数最优。",
        "若要比较长度和重叠效果，还需包含长章节及边界证据的公开资料，并单独记录资料版本。",
        "不同分词策略的结果应分别报告。", "",
        "## 默认 500/80 的逐题结果", "",
        "| 题目 | gold chunk | 首命中排名 | Recall@3 | 证据覆盖@3 |", "|---|---|---|---|---|",
    ]
    default = next(c for c in result["configurations"] if c["chunk_size"] == 500 and c["overlap"] == 80)
    for case in default["cases"]:
        lines.append(f"| {case['id']} | {', '.join(case['gold_chunk_ids'])} | {case['first_rank'] or '未命中'} | {case['recall_at_3']:.4f} | {case['evidence_coverage_at_3']:.4f} |")
    lines += ["", "## 标注备注", ""]
    lines.extend(f"- {case['id']}：{case['note']}" for case in default["cases"] if case["note"])
    lines += ["", "## 前三名未覆盖的证据", ""]
    gaps = []
    for case in default["cases"]:
        ranks = {hit["chunk_id"]: rank for rank, hit in enumerate(case["hits"], 1)}
        for item in case["evidence"]:
            positions = [ranks[cid] for cid in item["chunk_ids"] if cid in ranks]
            best = min(positions) if positions else None
            if best is None or best > 3:
                gaps.append(f"- {case['id']}：`{item['document']}` 的“{item['quote']}”未进前三名；最佳排名为 {best if best else '未命中'}。")
    lines.extend(gaps or ["当前标注的证据均在前三名中覆盖。"])
    lines.append("MRR 只关注第一条相关结果，不能代替完整证据覆盖率；以上缺口属于直接查询检索的观察，不是对真实 Agent 最终回答的判定。")
    lines += ["", "## 输入指纹", "", f"- dataset SHA256：`{result['dataset_sha256']}`", f"- gold SHA256：`{result['gold_sha256']}`"]
    lines.extend(f"- `{name}`：`{digest}`" for name, digest in result["sources_sha256"].items())
    lines += ["", "完整逐题排序、六组 gold chunk 映射、代码指纹见本次生成的 JSON（默认 results/retrieval/details.json）。", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=Path("examples/docs"))
    parser.add_argument("--dataset", type=Path, default=Path("eval/dataset.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("eval/retrieval_gold.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/retrieval/details.json"))
    parser.add_argument("--report", type=Path, default=Path("results/retrieval/summary.md"))
    args = parser.parse_args(argv)
    try:
        if args.output.resolve() == args.report.resolve():
            raise ValueError("--output 和 --report 不能指向同一文件")
        result = run_matrix(args.docs, args.dataset, args.gold)
        report = render_report(result)
        for path in (args.output, args.report):
            path.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        args.report.write_text(report, encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, IndexLoadError) as exc:
        print(f"检索评测失败：{exc}", file=sys.stderr)
        return 2
    print(f"已评测 {result['question_count']} 题 × {len(CONFIGS)} 组；分词器 {result['configurations'][0]['params']['tokenizer']}（无需 LLM）")
    print(f"报告：{args.report}；逐题结果：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
