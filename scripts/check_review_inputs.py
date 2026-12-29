"""检查人工复核所需的数据与人工列是否齐备，输出「还差什么」。

用途：D 名下两条收尾（双人独立标注、human_correct 汇总）依赖 12/29 正式实验的
原始结果。这批数据已随 8a96960 强制纳入版本库（.gitignore 仍排除后续运行产物）。
本脚本把「数据齐不齐、人填没填」变成一条可复现的检查命令，避免靠口头对齐。

用法：
    python scripts/check_review_inputs.py
    python scripts/check_review_inputs.py --results-dir results --json

全部齐备时退出码 0，否则 1。数据齐备后按提示运行 annotate_failures.py 即可出汇总。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotate_failures import LABELS, key, review_samples  # noqa: E402

GROUPS = [f"A{number}" for number in range(1, 6)]
NEXT_STEPS = [
    "python scripts/annotate_failures.py --results-dir results --out eval/labels.csv",
    "python scripts/annotate_failures.py --results-dir results --reviewer-b results/reviewer_b.csv",
]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def dataset_ids(path: Path) -> set[str]:
    ids = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                ids.add(json.loads(line)["id"])
    return ids


def trace_missing(trace_dir: Path, group: str, run_id: str) -> bool:
    if not run_id or Path(run_id).name != run_id:
        return True
    return not (
        (trace_dir / group / f"{run_id}.jsonl").is_file()
        or (trace_dir / f"{run_id}.jsonl").is_file()
    )


def check(results_dir: Path, trace_dir: Path, labels: Path,
          reviewer_b: Path, dataset: Path) -> dict:
    issues: list[dict] = []
    groups: dict[str, dict] = {}

    def issue(name: str, detail: str) -> None:
        issues.append({"item": name, "detail": detail})

    if not dataset.is_file():
        issue("题集", f"缺少 {dataset}")
        expected_ids: set[str] = set()
    else:
        expected_ids = dataset_ids(dataset)
        if not expected_ids:
            issue("题集", f"{dataset} 为空")

    for group in GROUPS:
        metrics_path = results_dir / group / "metrics.csv"
        sample_path = results_dir / group / "review_sample.csv"
        entry = {"metrics": False, "rows": 0, "sampled": 0, "reviewed": 0,
                 "human_labels": 0, "missing_traces": 0}
        groups[group] = entry

        if not metrics_path.is_file():
            issue(f"{group} 逐题结果", f"缺少 {metrics_path}")
            continue
        try:
            records = read_csv(metrics_path)
        except (OSError, csv.Error) as exc:
            issue(f"{group} 逐题结果", f"读取失败：{exc}")
            continue
        metrics = {row["id"]: row for row in records}
        if not records or len(metrics) != len(records):
            issue(f"{group} 逐题结果", "为空或题号重复")
            continue
        if expected_ids and set(metrics) != expected_ids:
            issue(f"{group} 逐题结果",
                  f"题号与 {dataset} 不一致（结果 {len(metrics)} 题 / 题集 {len(expected_ids)} 题）")
        entry["metrics"] = True
        entry["rows"] = len(records)
        entry["missing_traces"] = sum(
            trace_missing(trace_dir, group, row.get("run_id", "")) for row in records
        )
        if entry["missing_traces"]:
            issue(f"{group} 轨迹", f"{entry['missing_traces']} 条运行找不到轨迹文件（{trace_dir}）")

        if not sample_path.is_file():
            issue(f"{group} 抽查表", f"缺少 {sample_path}")
            continue
        try:
            counts, _ = review_samples(sample_path, metrics)
        except (ValueError, KeyError, OSError, csv.Error) as exc:
            issue(f"{group} 抽查表", str(exc))
            continue
        entry["sampled"] = counts["sampled"]
        entry["reviewed"] = counts["reviewed"]
        if counts["reviewed"] < counts["sampled"]:
            issue(f"{group} 抽查表",
                  f"human_correct 还有 {counts['sampled'] - counts['reviewed']}/{counts['sampled']} 条未填")

    manual = {"labels": False, "rows": 0, "label_a": 0, "label_b": 0,
              "disagreements": 0, "arbitrated": 0, "final": 0}
    if not labels.is_file():
        issue("复核主表", f"缺少 {labels}（先跑 annotate_failures.py 生成空白初稿）")
    else:
        try:
            rows = read_csv(labels)
        except (OSError, csv.Error) as exc:
            rows = []
            issue("复核主表", f"读取失败：{exc}")
        manual["labels"] = True
        manual["rows"] = len(rows)
        manual["label_a"] = sum(bool(r.get("human_label", "").strip()) for r in rows)
        manual["final"] = sum(bool(r.get("final_label", "").strip()) for r in rows)
        second: dict = {}
        if not reviewer_b.is_file():
            issue("第二份独立标注", f"缺少 {reviewer_b}")
        else:
            try:
                b_rows = read_csv(reviewer_b)
                second = {key(row): row for row in b_rows}
                if len(second) != len(b_rows):
                    issue("第二份独立标注", "存在重复的组/题号/运行编号")
            except (OSError, csv.Error, KeyError) as exc:
                issue("第二份独立标注", f"读取失败：{exc}")
        manual["label_b"] = sum(bool(row.get("human_label", "").strip())
                                for row in second.values())
        main_rows = {key(row): row for row in rows}
        if second and set(second) != set(main_rows):
            issue("第二份独立标注", "与主表不是同一批运行")
        for common in set(second) & set(main_rows):
            a = main_rows[common].get("human_label", "").strip()
            b = second[common].get("human_label", "").strip()
            if a and b and a != b:
                manual["disagreements"] += 1
                if main_rows[common].get("arbitration", "").strip():
                    manual["arbitrated"] += 1
        if manual["label_a"] < manual["rows"]:
            issue("复核主表", f"human_label 还有 {manual['rows'] - manual['label_a']}/{manual['rows']} 条未填")
        if manual["label_b"] < manual["rows"]:
            issue("第二份独立标注", f"human_label 还有 {manual['rows'] - manual['label_b']}/{manual['rows']} 条未填")
        if manual["disagreements"] > manual["arbitrated"]:
            issue("仲裁", f"{manual['disagreements'] - manual['arbitrated']} 条分歧未填 arbitration")
        unknown = {r.get("human_label", "").strip() for r in rows} - LABELS - {""}
        if unknown:
            issue("复核主表", f"含未知标签 {sorted(unknown)}")

    return {
        "ready": not issues,
        "issues": issues,
        "groups": groups,
        "manual": manual,
        "next_steps": NEXT_STEPS,
    }


def render(result: dict) -> str:
    lines = ["# 人工复核输入检查", ""]
    lines.append("状态：**齐备，可出汇总**" if result["ready"] else "状态：**尚未齐备**")
    lines += ["", "| 组 | 逐题结果 | 抽中 | 已填 human_correct | 缺轨迹 |",
              "|---|---:|---:|---:|---:|"]
    for group, entry in result["groups"].items():
        lines.append(f"| {group} | {entry['rows']} | {entry['sampled']} | "
                     f"{entry['reviewed']}/{entry['sampled']} | {entry['missing_traces']} |")
    m = result["manual"]
    lines += ["", f"复核主表 {m['rows']} 条：第一人标注 {m['label_a']}、第二人 {m['label_b']}、"
              f"分歧 {m['disagreements']}（已仲裁 {m['arbitrated']}）、定稿 {m['final']}。"]
    if result["issues"]:
        lines += ["", "## 还差什么", ""]
        lines += [f"- **{item['item']}**：{item['detail']}" for item in result["issues"]]
    lines += ["", "## 齐备后执行", "", "```bash"]
    lines += result["next_steps"]
    lines += ["```", "", "汇总输出到 `results/review_summary.md`；"
              "脚本只检查与汇总，不代填任何人工判断。"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="检查人工复核的数据与人工列是否齐备")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--trace-dir", type=Path, default=Path("traces"))
    parser.add_argument("--labels", type=Path, default=Path("eval/labels.csv"))
    parser.add_argument("--reviewer-b", type=Path, default=Path("results/reviewer_b.csv"))
    parser.add_argument("--dataset", type=Path, default=Path("eval/dataset.jsonl"))
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    result = check(args.results_dir, args.trace_dir, args.labels,
                   args.reviewer_b, args.dataset)
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render(result))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
