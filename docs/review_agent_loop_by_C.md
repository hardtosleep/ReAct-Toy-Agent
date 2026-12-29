# 循环与终止逻辑互审（成员 C）

互审对象：主分支 `fdb69a7` 上 A 负责的 `src/agent.py`、`src/termination.py`。
只读，**不改 A 的文件**；每条给出复现方式与建议，由 A 判断是否修。
结论依据是代码与单测，不涉及新造实验数据。

## 总体结论

四类终止集中在 `termination.check()`、`while True` 显式循环、每步落盘，这三条设计与
README 5.1–5.2 一致。解析容错（`parse_structured_output`）确实按「放宽怎么写、不放宽写没写」
实现：缺少 `action` / `final_answer` 一律判失败，空 `final_answer` 也判失败。
下面四条是复现后确认的边界问题，都不影响已发布的 225 条正式运行数据。

## C1（中）：注入 ToolRegistry 时，来源编号隔离失效

`Agent.__init__` 把外部传入的 `registry` 存为 `self._external_registry`，
而 `run()` 开头无条件执行 `self.citation = CitationRegistry()`，
随后只在 `self._external_registry is None` 时重建 `self.registry`。
单测注入的 registry 仍绑定**构造时**那个 citation 实例，于是注释里承诺的
「每次运行重置来源编号，避免上一题发出的 S1 泄漏到本题」在注入路径上不成立：
第二次 `run()` 检索同一个片段时，旧的 `_id_by_chunk` 还在，编号不会重新从 S1 发放，
`self.citation.validate()` 用的却是一个全新的空注册表，会把本次答案里的编号全部判为虚构。

复现（不改代码即可观察）：

```python
from src.agent import Agent
from src.tools import build_default_registry
from src.rag.citation import CitationRegistry
# 组装一个绑定固定 citation 的 registry 注入 Agent，连续 run 两次同一问题，
# 比较 agent.citation is registry 内持有的 citation，以及第二次的 sources。
```

建议：要么把 `self.citation` 重置后同步刷新注入 registry 的 citation 引用，
要么在 `_external_registry` 非空时跳过重置并在文档里写清「注入路径用于单测，不保证隔离」。
正式评测走默认路径（不注入），因此这项不影响 README 第 7 章数据。

## C2（中）：解析失败不重置停滞签名，格式抖动会误判 stall

`parse_structured_output` 失败时只 `state.parse_error_count += 1` 并 `continue`，
不碰 `state.last_signature` / `state.consecutive_same_action`。工具执行成功那一段才会更新签名。
于是「第 1 步 `search_docs(q)` → 第 2 步输出格式错误 → 第 3 步重试同一个
`search_docs(q)`」的合法纠错路径，会被 `consecutive_same_action` 累加到 2，
在 `termination.check()` 里触发 `stall`。此时解析失败本身没消耗步数，
模型其实根本没有重复执行工具，却被记成「循环停滞」。

复现：给一个假 LLM 依次返回
`{"action":"search_docs","action_input":{"query":"x"}}`、一段非 JSON、再第一条决策，
观察 `AgentResult.termination_reason`。建议解析失败时同时清零停滞计数与签名，
并在单测里锁定这条路径。

## C3（低）：`_pick_decision` 依赖「决策总在示例之后」这一未强制的假设

`_pick_decision` 反向遍历候选、取最后一个含 `action` 或 `final_answer` 的对象。
README 5.3 写的理由是「模型的真实决策总在思考与示例之后」。若模型在决策 JSON 之后
再补一段解释性示例（例如「格式应为 {\"action\": ...}」），最后一个候选会变成示例，
决策被静默替换。当前正式实验 479 次响应解析失败 0 次，未观察到该写法，属于潜在风险而非已发生缺陷。

建议：给候选打分（带 `thought`、值类型合法、位于 ```json 围栏内者优先），
或在解析失败时把候选个数与位置写进轨迹，方便事后定位，而不是只存 `raw[:300]`。

## C4（设计取舍，不是 bug）：步数耗尽前没有留给模型一次收尾机会

`termination.check()` 在循环顶部先判 `state.step >= state.max_steps`，
因此第 N 次工具执行完就退出，模型没有机会基于最后一次 observation 生成 `final_answer`。
这正是 A2（最多 3 步）出现 6 题无最终答案的直接原因，与
[实验复核](experiment_review.md) 里 D15、U05 的轨迹描述一致。
A3（8 步）与 A1（5 步）通过题数相同，说明 5 步已足够，不构成基线问题。

建议：保持现状并在 README 5.2 显式写明「步数耗尽不给收尾调用」，
避免读者把 A2 的空答案误读成模型能力退化。若将来要改，需重跑全部五组消融。

## 与已有单测的关系

`tests/test_agent_loop.py`、`tests/test_parsing.py` 覆盖了四类终止、解析容错、虚构编号等主路径。
C1 / C2 属于「注入路径」与「解析失败后重试」这两条组合路径，现有用例未覆盖；
建议 A 补两条回归测试即可，不需要改契约，也不影响冻结的题集与判定口径。
