"""离线汇总失败候选与人工复核结果，操作步骤见 eval/failure_taxonomy.md。"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


METRICS = [
    "id", "run_id", "category", "question", "answer", "correct", "strict_correct",
    "termination_reason", "steps", "retrieval_count", "source_count", "source_ids",
    "require_source", "citation_ok", "invalid_citations",
]
MANUAL = "human_label human_label_b arbitration human_note".split()
FIELDS = ["group", *METRICS, "trace_path", "actions", "auto_label", "evidence", *MANUAL, "final_label"]
LABELS = {f"F{number}" for number in range(1, 11)} | {"OK", "OTHER", "API"}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def boolean(value: str | bool) -> bool:
    normalized = str(value).strip().lower()
    if normalized not in {"1", "0", "true", "false"}:
        raise ValueError(f"请填写 True 或 False，实际为 {value!r}")
    return normalized in {"1", "true"}


def guess_label(row: dict) -> tuple[str, str]:
    reason = row.get("termination_reason", "")
    invalid = (row.get("invalid_citations") or "").strip()
    if invalid:
        return "F8", f"未发出的来源编号 {invalid}"
    if reason == "llm_error":
        return "API", "模型接口异常，单列排查"
    if reason == "max_steps":
        return "F7", "触发步数上限"
    if reason == "stall":
        return "F4", "连续同动作同参数"
    if reason == "parse_errors":
        return "F3", "连续解析失败"
    if boolean(row.get("require_source") or False) and not boolean(row.get("citation_ok") or False):
        return "F9", "题目要求来源，但答案没有有效来源编号"
    if (reason == "finished" and row.get("answer") and int(row.get("steps") or 0) == 0
            and not boolean(row.get("correct") or False)):
        return "F5", "未调用工具即作答，需排除正确拒答和关键词误判"
    return "", "需核对工具、参数、观察、检索词与评分规则"


def trace_info(directory: Path, group: str, row: dict) -> tuple[str, str]:
    run_id = row.get("run_id", "")
    if not run_id or Path(run_id).name != run_id:
        return "", "无有效运行编号"
    filename = run_id + ".jsonl"
    for path in (directory / group / filename, directory / filename):
        if not path.is_file():
            continue
        actions = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("run_id", run_id) != run_id or event.get("question_id", row["id"]) != row["id"]:
                    raise ValueError(f"{path} 与题目或运行编号不符")
                if event["kind"] == "observation":
                    actions.append(event["action"] + ("" if event["tool_ok"] else "(失败)"))
        return path.as_posix(), " → ".join(actions) or "未调用工具"
    return "", "缺少轨迹"


def review_samples(path: Path, metrics: dict) -> tuple[Counter, set]:
    samples = read_csv(path) if path.exists() else []
    counts = Counter(sampled=len(samples))
    reviewed_wrong = set()
    seen = set()
    for row in samples:
        item = metrics.get(row["id"])
        if not item or row["id"] in seen or any(
            row.get(field, "") != item.get(field, "") for field in ("question", "answer")
        ) or boolean(row["auto_correct"]) != boolean(item["correct"]):
            raise ValueError(f"{path} 的 {row['id']} 重复或与评测记录不符")
        seen.add(row["id"])
        if not row["human_correct"].strip():
            continue
        counts["reviewed"] += 1
        human = boolean(row["human_correct"])
        if not human:
            reviewed_wrong.add(row["id"])
        if boolean(row["auto_correct"]) != human:
            counts["fn" if human else "fp"] += 1
    return counts, reviewed_wrong


def key(row: dict) -> tuple:
    return row.get("group", ""), row["id"], row.get("run_id", "")


def merge_reviews(rows: list[dict], out: Path, reviewer_b: Path | None) -> None:
    previous_rows = read_csv(out) if out.exists() else []
    secondary_rows = read_csv(reviewer_b) if reviewer_b else []
    old = {key(row): row for row in previous_rows}
    second = {key(row): row for row in secondary_rows}
    if len(old) != len(previous_rows) or len(second) != len(secondary_rows):
        raise ValueError("复核表存在重复的题号与运行编号，需检查原文件")
    keys = {key(row) for row in rows}
    if reviewer_b and (reviewer_b.resolve() == out.resolve() or second.keys() != keys):
        raise ValueError("第二份独立标注文件须对应同一批运行，且与主文件分开")
    if any(any(previous.get(field) for field in MANUAL)
           for index, previous in old.items() if index not in keys):
        raise ValueError(f"{out} 含其他运行的人工标注，请另选 --out")
    for row in rows:
        previous = old.get(key(row), {})
        for field in MANUAL:
            row[field] = previous.get(field, "").strip()
        if reviewer_b:
            row["human_label_b"] = second[key(row)]["human_label"].strip()
        first, other, verdict = row["human_label"], row["human_label_b"], row["arbitration"]
        if {first, other, verdict} - LABELS - {""}:
            raise ValueError(f"{key(row)} 含未知标签")
        row["final_label"] = ""
        if first and other:
            row["final_label"] = first if first == other else verdict


def rate(count: int, total: int) -> str:
    return f"{count / total:.1%}" if total else "待复核"


def summary(rows: list[dict], groups: dict) -> str:
    lines = ["# 离线复核", "", "## 评分抽查", "",
             "| 组别 | 运行 | 抽中 | 已复核 | 自动误判为对 | 自动误判为错 | 误判率 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    total = sum(groups.values(), Counter())
    for group, counts in [*groups.items(), ("合计", total)]:
        error = rate(counts["fp"] + counts["fn"], counts["reviewed"])
        lines.append(f"| {group} | {counts['runs']} | {counts['sampled']} | {counts['reviewed']} "
                     f"| {counts['fp']} | {counts['fn']} | {error} |")
    paired = [row for row in rows if row["human_label"] and row["human_label_b"]]
    agreed = sum(row["human_label"] == row["human_label_b"] for row in paired)
    resolved = sum(row["human_label"] != row["human_label_b"] and bool(row["arbitration"]) for row in paired)
    lines.extend(["", "误判率只用已完成人工复核的样本计算。未填写时，零计数不代表评分没有误差。",
                  "", "## 失败候选", "",
                  f"共 {len(rows)} 条，涉及 {len({row['id'] for row in rows})} 道题，"
                  f"缺少轨迹 {sum(not row['trace_path'] for row in rows)} 条。按运行计数，自动标签仅供排查。",
                  "", f"双人标注 {len(paired)} 条，一致 {agreed} 条，一致率 {rate(agreed, len(paired))}，"
                  f"分歧 {len(paired) - agreed} 条，其中已仲裁 {resolved} 条。",
                  "", "| 标签 | 自动建议 | 人工定稿 |", "|---|---:|---:|"])
    auto = Counter(row["auto_label"] for row in rows)
    final = Counter(row["final_label"] for row in rows)
    for label in [*(f"F{number}" for number in range(1, 11)), "API", "OTHER", "OK", ""]:
        lines.append(f"| {label or '待判断'} | {auto[label]} | {final[label]} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从单组或五组评测结果生成复核表")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--csv", type=Path, default=Path("results/metrics.csv"))
    source.add_argument("--results-dir", type=Path, help="包含 A1 至 A5 的目录")
    parser.add_argument("--trace-dir", type=Path, default=Path("traces"))
    parser.add_argument("--out", type=Path, default=Path("eval/labels.csv"))
    parser.add_argument("--reviewer-b", type=Path, help="独立填写 human_label 的第二份 CSV")
    args = parser.parse_args(argv)
    root = args.results_dir or args.csv.parent
    sources = ([root / f"A{number}" / "metrics.csv" for number in range(1, 6)]
               if args.results_dir else [args.csv])
    rows, groups = [], {}
    for path in sources:
        if not path.is_file():
            parser.error(f"找不到 {path}，请先运行评测")
        group = path.parent.name or path.stem
        records = read_csv(path)
        metrics = {row["id"]: row for row in records}
        if not records or len(metrics) != len(records):
            parser.error(f"{path} 为空或题号重复")
        counts, reviewed_wrong = review_samples(path.with_name("review_sample.csv"), metrics)
        counts["runs"] = len(records)
        groups[group] = counts
        for record in records:
            label, evidence = guess_label(record)
            if boolean(record["correct"]) and record["id"] not in reviewed_wrong and not label:
                continue
            trace, actions = trace_info(args.trace_dir, group, record)
            rows.append({field: record.get(field, "") for field in METRICS})
            rows[-1].update(group=group, trace_path=trace, actions=actions, auto_label=label, evidence=evidence)

    merge_reviews(rows, args.out, args.reviewer_b)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = summary(rows, groups)
    destination = root / "review_summary.md"
    destination.write_text(report, encoding="utf-8")
    print(report)
    print(f"复核表 {args.out}，汇总 {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
