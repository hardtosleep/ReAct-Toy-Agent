"""批量评测入口：跑测试集、判定对错、产出 CSV 与汇总表。

判定规则（写进 README 7.2，改这里必须同步改文档）：
1. 对错：答案包含题目的全部 expect_keywords 记为答对。最粗但最可复现。
   比较前做归一化：NFKC 折叠全角、去掉所有空白、统一小写，避免「１８ 度」与「18度」
   这类纯书写差异被判错；关键词可用 `A|B` 表示任一命中即可。
2. 来源：题目标注 require_source=true 时，严格指标要求有有效引用，且无任何虚构编号。
   编号是否真实由 CitationRegistry 校验，模型自己写的编号骗不过这一关。
3. 人工抽查：--review-sample 按比例抽题写 review_sample.csv，用于复核自动判定的误判。
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

from .agent import Agent
from .config import load_config
from .metrics import summarize, to_markdown


def load_dataset(path: str) -> list[dict]:
    items = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def normalize(text: str) -> str:
    """NFKC 折叠全角、去空白、转小写。只消除书写差异，不做语义改写。"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text))).lower()


def is_correct(item: dict, answer: str | None) -> bool:
    if not answer:
        return False
    keywords = item.get("expect_keywords", [])
    got = normalize(answer)
    def matches(keyword: str) -> bool:
        if re.fullmatch(r"\d+(?:\.\d+)?", keyword):
            return bool(re.search(r"(?<!\d)(?<!\d\.)" + re.escape(keyword) + r"(?!\d|\.\d)", got))
        return keyword in got

    for raw in keywords:
        alternatives = [normalize(part) for part in str(raw).split("|") if normalize(part)]
        if alternatives and not any(matches(alt) for alt in alternatives):
            return False
    return bool(keywords)


def evaluate_item(agent: Agent, item: dict) -> dict:
    result = agent.run(item["question"], question_id=item["id"])
    require_source = bool(item.get("require_source"))
    correct = is_correct(item, result.answer)
    citation_ok = (not require_source or bool(result.sources)) and not result.invalid_citations
    return {
        "id": item["id"],
        "category": item.get("category", ""),
        "question": item["question"],
        "answer": result.answer or "",
        "correct": correct,
        "strict_correct": correct and citation_ok,
        "success": result.success,
        "steps": result.steps,
        "retrieval_count": result.retrieval_count,
        "source_count": len(result.sources),
        "source_ids": ";".join(s["source_id"] for s in result.sources),
        "require_source": require_source,
        "citation_ok": citation_ok,
        "invalid_citations": ";".join(result.invalid_citations),
        "termination_reason": result.termination_reason,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "latency_ms": result.latency_ms,
        "run_id": result.run_id,
    }


def save_report(dataset: list[dict], records: list[dict], out: Path, summary_path: Path,
                review_sample: float, seed: int, preserve_review: bool = False) -> str:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    summary = summarize(records)
    markdown = to_markdown(summary)
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).write_text(markdown, encoding="utf-8")

    if review_sample > 0:
        items = {str(item.get("id", str(i + 1))): item for i, item in enumerate(dataset)}
        k = min(max(1, round(len(records) * min(review_sample, 1.0))), len(records))
        picked = random.Random(seed).sample(records, k)
        review_path = out.parent / "review_sample.csv"
        if preserve_review and review_path.exists():
            return markdown
        with review_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=[
                "id", "category", "question", "answer", "auto_correct",
                "expect_keywords", "human_correct", "note",
            ])
            writer.writeheader()
            for row in picked:
                item = items.get(row["id"], {})
                writer.writerow({
                    "id": row["id"], "category": row["category"], "question": row["question"],
                    "answer": row["answer"], "auto_correct": row["correct"],
                    "expect_keywords": " & ".join(item.get("expect_keywords", [])),
                    "human_correct": "", "note": item.get("note", ""),
                })
        print(f"\n人工抽查 {len(picked)}/{len(records)} 题：{review_path}（填 human_correct 后回填误判率）")

    return markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ReAct-Toy-Agent 批量评测")
    parser.add_argument("--dataset", default="eval/dataset.jsonl", help="测试集路径")
    parser.add_argument("--output", default="results/metrics.csv", help="逐题结果 CSV")
    parser.add_argument("--summary", default="results/summary.md", help="汇总表 Markdown")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 题（冒烟用）")
    parser.add_argument("--max-steps", type=int, default=None, help="覆盖 MAX_STEPS")
    parser.add_argument("--mock", action="store_true", help="强制离线 mock 后端")
    parser.add_argument("--index-dir", default=None, help="覆盖索引目录")
    parser.add_argument("--no-few-shot", action="store_true", help="关闭 few-shot（消融 A4）")
    parser.add_argument("--no-retrieval", action="store_true",
                        help="关闭检索工具与知识库提示（消融 A5：对照组没有 RAG）")
    parser.add_argument("--review-sample", type=float, default=0.0,
                        help="人工抽查比例，如 0.2；产出 review_sample.csv")
    parser.add_argument("--seed", type=int, default=20261205, help="抽查抽样随机种子")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.mock:
        cfg.backend = "mock"
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.index_dir:
        cfg.index_dir = args.index_dir
    if args.no_retrieval:
        cfg.enable_retrieval = False

    dataset = load_dataset(args.dataset)
    if args.limit:
        dataset = dataset[: args.limit]
    if not dataset:
        print("测试集为空", file=sys.stderr)
        return 1

    agent = Agent(cfg=cfg, use_few_shot=not args.no_few_shot)
    if agent.retriever is None:
        print(f"[提示] 知识库不可用：{agent.index_error}", file=sys.stderr)

    records = []
    for index, item in enumerate(dataset, 1):
        item.setdefault("id", str(index))
        record = evaluate_item(agent, item)
        records.append(record)
        mark = "OK " if record["correct"] else "ERR"
        cite = f"来源 {record['source_count']}" if record["require_source"] else ""
        print(f"[{index}/{len(dataset)}] {mark} {record['id']} | {record['termination_reason']} "
              f"| 步数 {record['steps']} | {cite} | {item['question'][:26]}")

    out = Path(args.output)
    markdown = save_report(dataset, records, out, Path(args.summary), args.review_sample, args.seed)
    print("\n" + markdown)
    print(f"\n逐题结果：{out}")
    print(f"汇总表：{args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
