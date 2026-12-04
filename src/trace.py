"""轨迹记录：每步一条 JSONL，支撑离线重放与失败归因。

字段设计原则：足以重放与归因，但不落完整 prompt 原文（避免仓库与磁盘膨胀）。
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


class TraceWriter:
    def __init__(self, run_id: str, trace_dir: str = "traces") -> None:
        self.run_id = run_id
        self.dir = Path(trace_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{run_id}.jsonl"
        self._fh = self.path.open("a", encoding="utf-8")

    def write(self, **record) -> None:
        record.setdefault("run_id", self.run_id)
        record.setdefault("ts", round(time.time(), 3))
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def read_trace(path: str | Path) -> list[dict]:
    """读回一个轨迹文件，供失败标注脚本与离线分析使用。"""
    records = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
