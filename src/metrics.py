"""评测指标：把运行结果汇总成可写进 README 的表格数据。"""
from __future__ import annotations

from collections import Counter


def _avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0


def summarize(records: list[dict]) -> dict:
    total = len(records)
    if not total:
        return {"total": 0}

    correct = [r for r in records if r.get("correct")]
    successes = [r for r in records if r.get("success")]
    need_source = [r for r in records if r.get("require_source")]
    with_source = [r for r in need_source if r.get("citation_ok")]
    invalid = sum(len([x for x in str(r.get("invalid_citations", "")).split(";") if x]) for r in records)
    return {
        "total": total,
        "correct": len(correct),
        "success": len(successes),
        "accuracy": round(len(correct) / total, 4),
        "success_rate": round(len(successes) / total, 4),
        "avg_steps": _avg([float(r.get("steps", 0)) for r in records]),
        "avg_prompt_tokens": _avg([float(r.get("prompt_tokens", 0)) for r in records]),
        "avg_completion_tokens": _avg([float(r.get("completion_tokens", 0)) for r in records]),
        "avg_tokens": _avg([float(r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)) for r in records]),
        "avg_latency_ms": _avg([float(r.get("latency_ms", 0)) for r in records]),
        "termination_dist": dict(Counter(r.get("termination_reason", "unknown") for r in records)),
        "error_rate": round(sum(1 for r in records if not r.get("success")) / total, 4),
        "source_required": len(need_source),
        "citation_rate": round(len(with_source) / len(need_source), 4) if need_source else None,
        "avg_sources": _avg([float(r.get("source_count", 0)) for r in records]),
        "invalid_citations": invalid,
    }


def to_markdown(summary: dict) -> str:
    """生成可直接粘进 README 的指标表。"""
    citation_rate = summary.get("citation_rate")
    rows = [
        ("样本数", summary.get("total", 0)),
        ("答对题数", summary.get("correct", 0)),
        ("准确率", summary.get("accuracy", 0)),
        ("循环正常完成率", summary.get("success_rate", 0)),
        ("平均步数", summary.get("avg_steps", 0)),
        ("平均 token 消耗", summary.get("avg_tokens", 0)),
        ("平均耗时(ms)", summary.get("avg_latency_ms", 0)),
        ("平均来源数", summary.get("avg_sources", 0)),
        (
            f"引用有效率（{summary.get('source_required', 0)} 道需来源的题）",
            "无样本" if citation_rate is None else citation_rate,
        ),
        ("虚构来源编号数", summary.get("invalid_citations", 0)),
    ]
    lines = ["| 指标 | 数值 |", "|------|------|"]
    lines += [f"| {name} | {value} |" for name, value in rows]
    lines.append("")
    lines.append("| 终止原因 | 次数 |")
    lines.append("|----------|------|")
    for reason, count in sorted(summary.get("termination_dist", {}).items()):
        lines.append(f"| {reason} | {count} |")
    return "\n".join(lines)
