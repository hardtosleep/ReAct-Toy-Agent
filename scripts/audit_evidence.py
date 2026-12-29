"""离线核对答案所引片段是否覆盖全部标注证据。运行 python scripts/audit_evidence.py。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

GROUPS = ("A1", "A2", "A3", "A4", "A5")


def load_evidence(path: Path) -> dict[str, list[set[str]]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    config = next((item for item in data["configurations"]
                   if (item["chunk_size"], item["overlap"]) == (500, 80)), None)
    if config is None:
        raise ValueError(f"{path} 缺少 500/80 检索配置")
    evidence = {}
    for case in config["cases"]:
        qid = case["id"]
        chunks = [set(item["chunk_ids"]) for item in case["evidence"]]
        if qid in evidence or not chunks or not all(chunks):
            raise ValueError(f"{qid} 的证据标注重复或为空")
        evidence[qid] = chunks
    if not evidence or len(evidence) != data["question_count"]:
        raise ValueError("证据题数与检索报告不匹配")
    return evidence


def cited_chunks(folder: Path, run_id: str, qid: str) -> set[str]:
    if not run_id or Path(run_id).name != run_id:
        raise ValueError(f"{qid} 的 run_id 无效")
    path = folder / f"{run_id}.jsonl"
    with path.open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    if (not events or events[0]["kind"] != "start" or events[0]["question_id"] != qid
            or events[-1]["kind"] != "end" or any(event["run_id"] != run_id for event in events)):
        raise ValueError(f"{qid} 的轨迹不完整或不匹配：{path}")
    return {source["chunk_id"] for source in events[-1].get("sources", [])}


def audit_group(group: str, results: Path, traces: Path, evidence: dict) -> list[dict]:
    rows = []
    seen = set()
    with (results / group / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            qid = item["id"]
            if qid not in evidence:
                continue
            if qid in seen:
                raise ValueError(f"{group} 中 {qid} 重复")
            seen.add(qid)
            cited = cited_chunks(traces / group, item["run_id"], qid)
            expected = evidence[qid]
            missing = [str(index) for index, chunks in enumerate(expected, 1) if not chunks & cited]
            rows.append({
                "group": group, "id": qid, "run_id": item["run_id"],
                "cited_chunks": ";".join(sorted(cited)),
                "covered": len(expected) - len(missing), "total": len(expected),
                "all_covered": not missing, "missing_evidence_indices": ";".join(missing),
            })
    if missing_ids := evidence.keys() - seen:
        raise ValueError(f"{group} 缺少题目 {sorted(missing_ids)}")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--trace-dir", type=Path, default=Path("traces"))
    parser.add_argument("--details", type=Path, default=Path("results/retrieval/details.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or args.results_dir / "evidence.csv"
    rows = []
    try:
        evidence = load_evidence(args.details)
        for group in dict.fromkeys(args.groups):
            batch = audit_group(group, args.results_dir, args.trace_dir, evidence)
            rows.extend(batch)
            complete = sum(row["all_covered"] for row in batch)
            covered = sum(row["covered"] for row in batch)
            total = sum(row["total"] for row in batch)
            print(f"{group} 完整覆盖 {complete}/{len(batch)} 题，覆盖证据 {covered}/{total} 条")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"逐题明细已写入 {output}。证据覆盖仅核对引用片段，答案语义须另行复核。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
