"""一次评测五组配置。每题单独留存，使用 --resume 续跑中断的任务。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.agent import Agent
from src.config import load_config
from src.metrics import summarize
from src.run_eval import evaluate_item, load_dataset, save_report


GROUPS = {
    "A1": (5, True, True),
    "A2": (3, True, True),
    "A3": (8, True, True),
    "A4": (5, False, True),
    "A5": (5, True, False),
}


def signature(cfg, dataset, seed):
    sources = [*sorted((ROOT / "prompts").glob("*")), Path(cfg.index_dir) / "chunks.jsonl"]
    public = cfg.masked()
    for name in ("api_key", "base_url", "trace_dir", "max_retries", "request_timeout"):
        public.pop(name)
    public["service_sha256"] = hashlib.sha256(cfg.base_url.encode()).hexdigest()
    return {
        "config": public, "groups": {key: list(value) for key, value in GROUPS.items()},
        "seed": seed, "questions": len(dataset),
        "dataset_sha256": hashlib.sha256(json.dumps(dataset, sort_keys=True).encode()).hexdigest(),
        "inputs": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sources if path.is_file()},
    }


def run_group(name, directory, cfg, dataset, workers, seed):
    steps, few_shot, retrieval = GROUPS[name]
    group_cfg = replace(cfg, max_steps=steps, enable_retrieval=retrieval,
                        trace_dir=str(Path(cfg.trace_dir) / name))
    cache = directory / "records"
    cache.mkdir(parents=True, exist_ok=True)
    thread = threading.local()

    def run_one(index, item):
        path = cache / f"{index:03}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if not hasattr(thread, "agent"):
            thread.agent = Agent(cfg=group_cfg, use_few_shot=few_shot)
            if retrieval and not thread.agent.retriever:
                raise RuntimeError("请先使用 examples/docs 建立索引")
        row = evaluate_item(thread.agent, item)
        if row["termination_reason"] == "llm_error":
            raise RuntimeError(f"接口请求失败，检查轨迹 {row['run_id']} 后用 --resume 续跑")
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)
        return row

    records = [None] * len(dataset)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(run_one, index, item): index for index, item in enumerate(dataset)}
        try:
            for count, task in enumerate(as_completed(tasks), 1):
                row = task.result()
                records[tasks[task]] = row
                print(f"{name} {count}/{len(dataset)} {row['id']} {row['termination_reason']}", flush=True)
        except BaseException:
            for task in tasks:
                task.cancel()
            raise
    save_report(dataset, records, directory / "metrics.csv", directory / "summary.md",
                0.2, seed, preserve_review=True)
    return summarize(records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="eval/dataset.jsonl")
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    cfg = load_config()
    if args.mock:
        cfg = replace(cfg, backend="mock", model="mock", base_url="", api_key="")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("并发数与题数必须为正数")
    dataset = load_dataset(args.dataset)[:args.limit]
    if not dataset or len({item.get("id") for item in dataset if item.get("id")}) != len(dataset):
        parser.error("题集不能为空，每题须有唯一 ID")
    if cfg.backend != "mock" and cfg.max_tokens <= 0:
        parser.error("真实评测需固定 MAX_TOKENS，如 1024")
    root = args.results_dir or Path("results/mock" if cfg.backend == "mock" else "results")
    root.mkdir(parents=True, exist_ok=True)
    if cfg.backend == "mock":
        cfg = replace(cfg, trace_dir=str(root / "traces"))
    manifest = root / "manifest.json"
    current = signature(cfg, dataset, args.seed)
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text(encoding="utf-8")) != current:
            parser.error("已有实验。配置相同时可 --resume，否则请更换 --results-dir")
    elif any((root / name).exists() for name in GROUPS):
        parser.error("已有分组但缺少清单，请更换 --results-dir")
    else:
        manifest.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# 五组消融实验", "",
        f"后端 {cfg.backend}，模型 {cfg.model or 'mock'}，每组 {len(dataset)} 题，"
        f"温度 {cfg.temperature}，单轮输出上限 {cfg.max_tokens} token。", "",
        "|组|步数上限|示例|检索|关键词通过|严格通过|平均步数|平均 token|引用合规率|",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, (steps, few_shot, retrieval) in GROUPS.items():
        data = run_group(name, root / name, cfg, dataset, args.workers, args.seed)
        rate = data["citation_rate"]
        label = "—" if rate is None else f"{rate:.1%}"
        lines.append(f"|{name}|{steps}|{'开' if few_shot else '关'}|{'开' if retrieval else '关'}|"
                     f"{data['correct']}|{data['strict_correct']}|{data['avg_steps']}|"
                     f"{data['avg_tokens']}|{label}|")
        (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
