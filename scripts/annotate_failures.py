"""失败样本标注辅助：从评测结果生成初稿标签，等待人工复核。

用法：
    python scripts/annotate_failures.py --csv results/metrics.csv --out eval/labels.csv

重要：脚本给出的是**启发式初稿**，不能直接当作标注结果。
它只负责把明显可判的类别先分出来，剩下的留给人工看轨迹。
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def guess_label(row: dict) -> tuple[str, str]:
    """返回 (标签, 依据)。规则刻意保守，拿不准就交给人工。"""
    reason = row.get("termination_reason", "")
    steps = int(row.get("steps") or 0)
    invalid = (row.get("invalid_citations") or "").strip()
    require_source = str(row.get("require_source", "")).strip().lower() == "true"
    citation_ok = str(row.get("citation_ok", "")).strip().lower() == "true"

    if invalid:
        return "F8", f"答案引用了未发出的来源编号：{invalid}"
    if reason == "max_steps":
        return "F7", "触发步数上限"
    if reason == "stall":
        return "F4", "连续同动作同参数"
    if reason == "parse_errors":
        return "F3", "连续解析失败"
    if require_source and not citation_ok:
        return "F9", "题目要求来源，但答案没有有效来源编号"
    if steps == 0:
        return "F5", "未调用任何工具即作答"
    return "", "需人工判断（工具误选 / 参数幻觉 / 观察误读 / 检索词不当）"


def main() -> int:
    parser = argparse.ArgumentParser(description="生成失败样本标注初稿")
    parser.add_argument("--csv", default="results/metrics.csv", help="逐题评测结果")
    parser.add_argument("--out", default="eval/labels.csv", help="标注初稿输出")
    args = parser.parse_args()

    source = Path(args.csv)
    if not source.exists():
        raise SystemExit(f"找不到 {source}，请先运行 python -m src.run_eval")

    rows = []
    with source.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("correct") == "True":
                continue
            label, evidence = guess_label(row)
            rows.append({
                "id": row.get("id", ""),
                "category": row.get("category", ""),
                "question": row.get("question", ""),
                "termination_reason": row.get("termination_reason", ""),
                "steps": row.get("steps", ""),
                "retrieval_count": row.get("retrieval_count", ""),
                "source_count": row.get("source_count", ""),
                "invalid_citations": row.get("invalid_citations", ""),
                "auto_label": label,
                "human_label": "",
                "evidence": evidence,
            })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else
                                ["id", "category", "question", "termination_reason",
                                 "steps", "auto_label", "human_label", "evidence"])
        writer.writeheader()
        writer.writerows(rows)

    dist = Counter(r["auto_label"] or "待人工" for r in rows)
    print(f"失败样本 {len(rows)} 条，标签初稿：")
    for label, count in sorted(dist.items()):
        print(f"  {label}: {count}")
    print(f"\n初稿已写入 {out}，请人工复核 human_label 列。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
