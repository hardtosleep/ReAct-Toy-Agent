"""单题命令行入口。

用法：
    python -m src.cli --question "南京今天气温多少，换算成华氏度"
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ReAct-Toy-Agent 单题问答")
    parser.add_argument("--question", required=True, help="要提问的问题")
    parser.add_argument("--verbose", action="store_true", help="打印每一步的思考与观察")
    parser.add_argument("--mock", action="store_true", help="强制使用离线 mock 后端")
    parser.add_argument("--max-steps", type=int, default=None, help="覆盖 MAX_STEPS")
    parser.add_argument("--memory", action="store_true", help="开启短期记忆（消融实验 A2）")
    parser.add_argument("--no-few-shot", action="store_true", help="关闭 few-shot 示例（消融实验 A4）")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.mock:
        cfg.backend = "mock"
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps

    agent = Agent(cfg=cfg, use_memory=args.memory, use_few_shot=not args.no_few_shot)
    result = agent.run(args.question)

    if args.verbose:
        print("=" * 60)
        for record in read_trace(result.trace_path):
            kind = record.get("kind")
            if kind == "start":
                print(f"[开始] 后端={record.get('backend')} 模型={record.get('model')}")
            elif kind == "observation":
                print(f"[Step {record.get('step')}] 思考：{record.get('thought')}")
                print(f"          动作：{record.get('action')} 参数：{record.get('action_input')}")
                print(f"          观察：{record.get('observation')}")
            elif kind == "parse_error":
                print(f"[Step {record.get('step')}] 格式错误：{record.get('error')}")
            elif kind == "final":
                print(f"[Step {record.get('step')}] 收敛：{record.get('thought')}")
        print("=" * 60)

    print(f"问题：{result.question}")
    print(f"答案：{result.answer}")
    print(f"终止原因：{result.termination_reason} | 工具步数：{result.steps} | "
          f"token：{result.prompt_tokens}+{result.completion_tokens} | 耗时：{result.latency_ms}ms")
    print(f"轨迹：{result.trace_path}")
    if result.error:
        print(f"错误：{result.error}", file=sys.stderr)
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
