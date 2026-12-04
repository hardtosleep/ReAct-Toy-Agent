# ReAct-Toy-Agent

一个带推理循环与工具调用的最小可复现 Agent 系统。核心循环手写，不依赖 LangChain 等编排框架，全程记录可审计的执行轨迹。

> 2026 大模型技术基础课程大作业 · 南京大学

---

## 1. 组员名单与分工

| 姓名 | 学号 | 负责模块 | 主要文件 |
|------|------|----------|----------|
| 待填 | 待填 | Agent 核心循环与终止判定 | `src/agent.py`、`src/termination.py` |
| 待填 | 待填 | 工具层与 Prompt | `src/tools.py`、`src/prompt.py`、`prompts/` |
| 待填 | 待填 | LLM 客户端、配置、短期记忆 | `src/llm_client.py`、`src/config.py`、`src/memory.py` |
| 待填 | 待填 | 轨迹日志、评测框架、文档 | `src/trace.py`、`src/metrics.py`、`src/run_eval.py`、`eval/`、`README.md` |

## 2. 选题背景与动机

大语言模型具备较强的语言理解与生成能力，但单次调用缺少与外部世界交互、获取实时信息和执行确定性计算的手段。Agent 范式通过引入工具调用与多轮循环，把模型从「一次性文本生成器」变成「能分步骤完成任务的决策体」。

ReAct 由 Yao 等人于 2022 年提出：模型在每一轮交替产生推理痕迹（Thought）与结构化动作（Action），执行动作后把环境返回的观察结果（Observation）回灌上下文，再进入下一轮推理，直至给出最终答案。

本项目把这一机制完整拆开实现，目标是让每一步都可见、可改、可测，而不是调用一个黑盒框架。

## 3. 与已有 toy ReAct 实现的差异

本选题属于课程中的常见方向，为避免与同类项目雷同，本项目确立三条差异化设计：

1. **手写核心循环**。不使用编排框架，循环状态机、prompt 拼接、终止判定均为自研代码。代价是要自己处理格式容错与异常隔离，收益是每个决策点都能单测。
2. **全量轨迹日志**。每步写一条 JSONL（`traces/*.jsonl`），包含 thought、action、action_input、observation、token 与耗时，可离线重放与逐步骤归因。
3. **失败模式分类学**。基于真实轨迹标注归纳 7 类失败模式（见 `eval/failure_taxonomy.md`），形成带统计数据的 taxonomy。这是本项目最主要的原创数据产出。

ReAct 机制本身引用 Yao 等人 2022 年的论文，本项目将其定位为基线方法，原创部分在观测、评测与失败分析。

## 4. 系统设计与架构

```text
┌───────────────────────────────────────────────┐
│  交互层  cli.py / run_eval.py                  │
├───────────────────────────────────────────────┤
│  控制层  agent.py（状态机）· termination.py     │
├───────────────────────────────────────────────┤
│  能力层  prompt.py · tools.py · memory.py       │
├───────────────────────────────────────────────┤
│  接口层  llm_client.py（OpenAI 兼容，可配置）    │
├───────────────────────────────────────────────┤
│  支撑层  trace.py · config.py · metrics.py      │
└───────────────────────────────────────────────┘
```

模块职责与接口契约：

| 模块 | 职责 | 对外接口 |
|------|------|----------|
| `agent.py` | 循环状态机、上下文组织 | `Agent.run(question)` |
| `termination.py` | 四类终止条件集中判断 | `check(state)` |
| `prompt.py` | 模板渲染、工具清单注入、历史拼接 | `build_messages(state, registry)` |
| `tools.py` | 注册、Schema 校验、执行、超时与异常隔离 | `ToolRegistry.execute(name, args)` |
| `llm_client.py` | 多后端适配、重试、token 统计 | `client.chat(messages)` |
| `trace.py` | 逐步写 JSONL、离线读取 | `TraceWriter.write(**record)` |
| `metrics.py` | 汇总指标、生成 Markdown 表 | `summarize(records)` |

接口约束：模块之间只通过 `AgentStep` / `ToolSpec` / `ToolResult` 三个数据结构交互，任一模块不得直接读写另一模块的私有状态。

## 5. 核心机制

### 5.1 循环状态机

| 状态 | 含义 | 后继 |
|------|------|------|
| `INIT` | 接收问题，初始化上下文 | `THINK` |
| `THINK` | 调用 LLM，产出结构化输出 | `ACT` / `FINISH` / `RETRY` |
| `ACT` | 校验并执行工具 | `OBSERVE` |
| `OBSERVE` | 观察结果回灌上下文 | `THINK` |
| `FINISH` | 输出答案或明确失败 | 终止 |

### 5.2 四类终止条件

| 条件 | 判定 |
|------|------|
| 正常完成 | LLM 输出含 `final_answer` |
| 步数耗尽 | `step >= MAX_STEPS`（默认 8） |
| 连续解析失败 | `parse_error_count >= 3` |
| 循环停滞 | 连续 2 轮同 Action 同 Action Input |

### 5.3 输出协议

模型每轮必须返回单个 JSON 对象：

```json
{"thought": "这一步的推理", "action": "工具名", "action_input": {"参数名": "参数值"}}
```

或

```json
{"thought": "得出答案的依据", "final_answer": "给用户的答案"}
```

解析失败不抛异常，而是把错误信息作为新一轮反馈喂回模型，并计入 `parse_error_count`。

### 5.4 工具

| 工具 | 功能 | 数据来源 |
|------|------|----------|
| `calculator` | 数学表达式求值 | 内置 AST 白名单，禁止函数调用 |
| `weather_mock` | 城市天气查询 | 本地固定数据表 |
| `search_mock` | 概念检索 | 本地小型语料 |
| `unit_convert` | 温度 / 距离换算 | 内置换算规则 |

工具全部使用本地固定数据，不调用真实网络 API。理由：评测必须可复现，外部接口抖动会把模型能力问题和网络问题混在一起。

## 6. 环境依赖与运行

### 6.1 依赖

Python 3.10+。`mock` 后端零第三方依赖，装不装 `openai` 都能跑通 demo 与单测。

```bash
pip install -r requirements.txt
```

### 6.2 配置

```bash
cp .env.example .env
# LLM_BACKEND=mock       离线跑通用，无需密钥
# LLM_BACKEND=openai     接真实服务，需填 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
```

`.env` 已在 `.gitignore` 中排除，切勿把密钥写进代码或提交。

### 6.3 运行

```bash
# 单题：离线 mock 后端，开箱可跑
python -m src.cli --question "南京今天气温多少？" --verbose

# 单题：接真实模型
python -m src.cli --question "南京今天气温换算成华氏度是多少？" --verbose

# 批量评测（生成 results/metrics.csv 与 results/summary.md）
python -m src.run_eval --dataset eval/dataset.jsonl

# 生成失败标注初稿
python scripts/annotate_failures.py

# 单元测试
pytest tests/ -q
```

### 6.4 切换后端

| 后端 | `LLM_BASE_URL` | 示例模型 |
|------|----------------|----------|
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` |
| Qwen | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus` |
| GLM | `https://open.bigmodel.cn/api/paas/v4` | `glm-4-flash` |

切换只改 `.env` 三项，不改任何业务代码。评测报告必须注明所用模型与运行日期，否则结果不可比。

## 7. 实验结果

> 以下数据需在真实模型上跑完后填入，`mock` 后端的结果只用于验证流程，不作为实验结论。

主指标（运行 `python -m src.run_eval` 后由 `results/summary.md` 自动生成）：

| 指标 | 数值 |
|------|------|
| 样本数 | 待填 |
| 准确率 | 待填 |
| 循环正常完成率 | 待填 |
| 平均步数 | 待填 |
| 平均 token 消耗 | 待填 |

消融实验（同一样本集、同一温度、同一模型）：

| 编号 | 变量 | 对照组 | 实验组 | 结论 |
|------|------|--------|--------|------|
| A1 | ReAct 循环 | 单次直接作答 | 完整循环 | 待填 |
| A2 | 短期记忆 | 关闭 | 开启窗口 | 待填 |
| A3 | max_steps | 3 / 5 / 8 | 逐档对比 | 待填 |

失败模式分布与典型案例见 `eval/failure_taxonomy.md`。

## 8. 局限性与后续工作

- 工具为本地固定数据，未接入真实检索与在线 API，因此不能验证真实开放域场景。
- 判定采用关键词匹配，只能粗粒度衡量正确性，无法区分「答案对但表述差」与「答案错」。
- 短期记忆仅做窗口截断，未引入长期记忆与向量检索。
- 单 Agent，未涉及多角色协作与规划分解。
- 后续可做：真实工具接入、置信度校准与自适应终止、轨迹可视化面板。

## 9. 参考资料

1. Yao, S. et al. **ReAct: Synergizing Reasoning and Acting in Language Models**. arXiv:2210.03629, 2022. https://arxiv.org/abs/2210.03629
2. Schick, T. et al. **Toolformer: Language Models Can Teach Themselves to Use Tools**. arXiv:2302.04761, 2023. https://arxiv.org/abs/2302.04761
3. Shinn, N. et al. **Reflexion: Language Agents with Verbal Reinforcement Learning**. arXiv:2303.11366, 2023. https://arxiv.org/abs/2303.11366
4. Wang, X. et al. **Self-Consistency Improves Chain of Thought Reasoning in Language Models**. arXiv:2203.11171, 2022. https://arxiv.org/abs/2203.11171
5. OpenAI. Function Calling / Tool Calling API 文档，用于确定工具 Schema 与结构化输出格式。

## 10. 开源代码与许可证

- 本项目核心循环为自研实现，未复制任何现有 Agent 框架代码。
- 第三方依赖：`openai`（Apache-2.0）、`python-dotenv`（BSD-3-Clause）、`jsonschema`（MIT）、`pytest`（MIT）。实际许可证以各库发布版本为准。
- 模型服务按各家服务条款使用，本项目不对模型权重主张任何权利。
- 本项目代码以 MIT 许可证发布，见 `LICENSE`。

## 11. 复现命令汇总

```bash
git clone <repo-url> && cd ReAct-Toy-Agent
pip install -r requirements.txt
cp .env.example .env          # 保持 LLM_BACKEND=mock 可离线验证
pytest tests/ -q
python -m src.cli --question "南京今天气温多少？" --verbose
python -m src.run_eval --dataset eval/dataset.jsonl
```
