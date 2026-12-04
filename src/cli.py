"""单题命令行入口。

用法：
    python -m src.cli --question "根据资料，项目需要提交哪些内容？"
    python -m src.cli --question "..." --verbose       # 打印每一步
    python -m src.cli --question "..." --mock          # 强制离线后端
    python -m src.cli --question "..." --max-steps 3   # 覆盖步数上限
"""
from __future__ import annotations

import argparse
import sys

from .agent import Agent
from .config import load_config
from .trace import read_trace


def _print_sources(result) -> None:
    if result.sources:
        print("来源：")
        for item in result.sources:
            print(f"  [{item['source_id']}] {item['label']}")
    elif result.retrieval_count:
        print("来源：（检索过，但答案未标注有效来源编号）")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ReAct-Toy-Agent 单题问答")
    parser.add_argument("--question", required=True, help="要提问的问题")
    parser.add_argument("--verbose", action="store_true", help="打印每一步的思考与观察")
    parser.add_argument("--mock", action="store_true", help="强制使用离线 mock 后端")
    parser.add_argument("--max-steps", type=int, default=None, help="覆盖 MAX_STEPS")
    parser.add_argument("--index-dir", default=None, help="覆盖索引目录 INDEX_DIR")
    parser.add_argument("--memory", action="store_true", help="开启短期记忆（消融实验 A2）")
    parser.add_argument("--no-few-shot", action="store_true", help="关闭 few-shot 示例（消融实验 A4）")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.mock:
        cfg.backend = "mock"
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.index_dir:
        cfg.index_dir = args.index_dir

    agent = Agent(cfg=cfg, use_memory=args.memory, use_few_shot=not args.no_few_shot)

    if args.verbose and agent.retriever is None:
        print(f"[提示] 知识库不可用：{agent.index_error}", file=sys.stderr)

    result = agent.run(args.question)

    if args.verbose:
        print("=" * 60)
        for record in read_trace(result.trace_path):
            kind = record.get("kind")
            if kind == "start":
                print(f"[开始] 后端={record.get('backend')} 模型={record.get('model')} "
                      f"知识库={record.get('index_docs')} 文档 / {record.get('index_chunks')} 片段")
            elif kind == "observation":
                print(f"[Step {record.get('step')}] 思考：{record.get('thought')}")
                print(f"          动作：{record.get('action')} 参数：{record.get('action_input')}")
                print(f"          观察：{record.get('observation')}")
            elif kind == "retrieval":
                print(f"          检索：{record.get('query')} → 命中 {record.get('hits')} 条，"
                      f"来源 {record.get('source_ids')}")
            elif kind == "parse_error":
                print(f"[Step {record.get('step')}] 格式错误：{record.get('error')}")
            elif kind == "final":
                print(f"[Step {record.get('step')}] 收敛：{record.get('thought')}")
        print("=" * 60)

    print(f"问题：{result.question}")
    print(f"答案：{result.answer}")
    _print_sources(result)
    print(f"终止原因：{result.termination_reason} | 工具步数：{result.steps} | "
          f"检索次数：{result.retrieval_count} | "
          f"token：{result.prompt_tokens}+{result.completion_tokens} | 耗时：{result.latency_ms}ms")
    print(f"轨迹：{result.trace_path}")
    if result.invalid_citations:
        print(f"警告：答案引用了不存在的来源编号 {result.invalid_citations}，已记录到轨迹。",
              file=sys.stderr)
    if result.error:
        print(f"错误：{result.error}", file=sys.stderr)
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
