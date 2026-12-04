"""批量评测入口：跑测试集、判定对错、产出 CSV 与汇总表。

判定规则：
1. 对错：答案包含题目的全部 expect_keywords 记为答对。最粗但最可复现。
2. 来源：题目标注 require_source=true 时，答案必须至少带一个真实存在的来源编号。
   编号是否真实由 CitationRegistry 校验，模型自己写的编号骗不过这一关。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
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


def is_correct(item: dict, answer: str | None) -> bool:
    if not answer:
        return False
    keywords = item.get("expect_keywords", [])
    return all(str(kw) in answer for kw in keywords)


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
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.mock:
        cfg.backend = "mock"
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.index_dir:
        cfg.index_dir = args.index_dir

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
        result = agent.run(item["question"], question_id=item.get("id", str(index)))
        require_source = bool(item.get("require_source"))
        record = {
            "id": item.get("id", str(index)),
            "category": item.get("category", ""),
            "question": item["question"],
            "answer": result.answer or "",
            "correct": is_correct(item, result.answer),
            "success": result.success,
            "steps": result.steps,
            "retrieval_count": result.retrieval_count,
            "source_count": len(result.sources),
            "source_ids": ";".join(s["source_id"] for s in result.sources),
            "require_source": require_source,
            "citation_ok": (not require_source) or bool(result.sources),
            "invalid_citations": ";".join(result.invalid_citations),
            "termination_reason": result.termination_reason,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "latency_ms": result.latency_ms,
            "run_id": result.run_id,
        }
        records.append(record)
        mark = "OK " if record["correct"] else "ERR"
        cite = f"来源 {record['source_count']}" if require_source else ""
        print(f"[{index}/{len(dataset)}] {mark} {record['id']} | {record['termination_reason']} "
              f"| 步数 {record['steps']} | {cite} | {item['question'][:26]}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    summary = summarize(records)
    markdown = to_markdown(summary)
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(markdown, encoding="utf-8")

    print("\n" + markdown)
    print(f"\n逐题结果：{out}")
    print(f"汇总表：{args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
