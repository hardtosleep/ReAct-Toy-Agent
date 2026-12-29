"""把失败候选的轨迹摊成一份人工标注工作表，减少逐个翻 jsonl 的成本。

只做「整理证据」，不做任何判断：刻意不输出 ``auto_label``、``evidence``、
``correct`` 等自动判定列，避免污染两位标注者的独立判断。分类口径见
``eval/failure_taxonomy.md``，填写位置仍是两份 CSV 的 ``human_label`` 列。

用法：
    python scripts/build_annotation_worksheet.py
    python scripts/build_annotation_worksheet.py --labels eval/labels.csv \
        --trace-dir traces --out docs/标注工作表.md
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HEADER = """# 失败候选人工标注工作表

由 `python scripts/build_annotation_worksheet.py` 从 `eval/labels.csv` 与 `traces/` 自动生成，
请勿手工编辑本文件；改动候选后重跑脚本即可。

**本表刻意不含 `auto_label` 与 `evidence`。** 先读
[失败分类学](../eval/failure_taxonomy.md)，再填写：

- 第一遍（Pass 1）：`eval/labels.csv` 的 `human_label`
- 第二遍（Pass 2）：`results/reviewer_b.csv` 的 `human_label`

分歧写入主表 `arbitration` 列。2026-12-29 已由 AI 按两套判据双遍完成并仲裁
（非两名组员人工独立标注），过程与局限见 [标注记录](标注记录.md)。

"""


def read_labels(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_trace(path: Path) -> list[dict]:
    events: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def clip(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit] + " …（截断）"


def observation_brief(raw: str, limit: int) -> str:
    """把工具返回压成一行：成功时列命中来源，失败时列错误信息。"""
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return clip(raw, limit)
    if not isinstance(payload, dict):
        return clip(str(payload), limit)
    pieces: list[str] = []
    if "ok" in payload:
        pieces.append(f"ok={payload['ok']}")
    results = payload.get("results")
    if isinstance(results, list):
        hits = []
        for item in results[:5]:
            if isinstance(item, dict):
                hits.append(f"{item.get('source_id', '?')}({item.get('score', '?')})")
        pieces.append("命中 " + (", ".join(hits) if hits else "无"))
    for field in ("error", "message", "warning"):
        if payload.get(field):
            pieces.append(f"{field}={clip(payload[field], limit // 2)}")
            break
    return "; ".join(pieces) if pieces else clip(json.dumps(payload, ensure_ascii=False), limit)


def describe(row: dict, trace_dir: Path, limit: int) -> str:
    group, qid, run_id = row.get("group", ""), row.get("id", ""), row.get("run_id", "")
    lines = [f"### {group} / {qid} / {run_id}", ""]
    trace_path = row.get("trace_path") or ""
    if not trace_path and run_id:
        candidate = trace_dir / group / f"{run_id}.jsonl"
        trace_path = str(candidate) if candidate.is_file() else ""
    lines.append(f"- 轨迹：`{trace_path or '缺失'}`")
    lines.append(f"- 问题：{clip(row.get('question', ''), limit)}")
    lines.append(f"- 回答：{clip(row.get('answer', ''), limit) or '（空回答）'}")

    events: list[dict] = []
    if trace_path:
        path = Path(trace_path)
        if not path.is_absolute():
            # 先按 --trace-dir 定位（便于在临时目录里跑测试），再退回仓库根目录
            candidates = [trace_dir / group / path.name, ROOT / path]
            path = next((p for p in candidates if p.is_file()), candidates[0])
        if path.is_file():
            events = read_trace(path)
        else:
            lines.append("- 轨迹文件未找到，请按 `run_id` 找回原文件后再判断")
    if not events:
        lines.append("- 动作：`" + (row.get("actions") or "无记录") + "`")
        return "\n".join(lines) + "\n"

    start = next((e for e in events if e.get("kind") == "start"), {})
    end = next((e for e in events if e.get("kind") == "end"), {})
    final = next((e for e in events if e.get("kind") == "final"), {})
    lines.append(
        f"- 运行：max_steps={start.get('max_steps', '?')}, "
        f"tools={','.join(start.get('tools') or []) or '?'}, "
        f"termination={end.get('termination_reason', '?')}, "
        f"steps={end.get('steps', '?')}, "
        f"parse_error_count={end.get('parse_error_count', '?')}"
    )
    observations = [e for e in events if e.get("kind") == "observation"]
    if observations:
        lines.append("- 动作与观察：")
        for event in observations:
            action = event.get("action", "?")
            arg = clip(json.dumps(event.get("action_input", {}), ensure_ascii=False), limit // 2)
            lines.append(
                f"  {event.get('step', '?')}. `{action}({arg})` → "
                f"{observation_brief(event.get('observation', ''), limit // 2)}"
                f"（tool_ok={event.get('tool_ok', '?')}）"
            )
    else:
        lines.append("- 动作与观察：无 observation 事件（未调用工具）")
    citations = final.get("citations") or []
    invalid = final.get("invalid_citations") or []
    lines.append(
        f"- 引文：{','.join(citations) or '无'}；无效引文：{','.join(invalid) or '无'}"
    )
    return "\n".join(lines) + "\n"


def build(labels: Path, trace_dir: Path, limit: int) -> str:
    rows = read_labels(labels)
    parts = [HEADER, f"共 {len(rows)} 条候选。下表按主表顺序排列，便于逐行对照填写。\n\n"]
    for index, row in enumerate(rows, 1):
        body = describe(row, trace_dir, limit).replace(
            f"### {row.get('group', '')} / {row.get('id', '')} / {row.get('run_id', '')}",
            f"### [{index:02d}] {row.get('group', '')} / {row.get('id', '')} / {row.get('run_id', '')}",
            1,
        )
        parts.append(body)
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成人工标注工作表（只整理证据，不代判断）")
    parser.add_argument("--labels", type=Path, default=ROOT / "eval/labels.csv")
    parser.add_argument("--trace-dir", type=Path, default=ROOT / "traces")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/标注工作表.md")
    parser.add_argument("--max-chars", type=int, default=700, help="单段文本截断长度")
    args = parser.parse_args(argv)
    if not args.labels.is_file():
        print(f"缺少主表：{args.labels}", file=sys.stderr)
        return 1
    text = build(args.labels, args.trace_dir, args.max_chars)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"已生成 {args.out}：{len(read_labels(args.labels))} 条候选，{len(text)} 字符")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
