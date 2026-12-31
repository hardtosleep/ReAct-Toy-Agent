# ReAct-Toy-Agent

一个支持本地文档知识库的 ReAct Agent：手写推理循环，把用户自己的资料做成可检索索引，回答时给出可核对的来源。核心循环与检索层均为自研实现，不依赖 LangChain 等编排框架，全程记录可审计的执行轨迹。

> 2026 大模型技术基础课程大作业 · 南京大学

> 正式评测见[第 7 节](#7-实验结果)，分工进展见[每周任务](docs/每周任务.md)，早期计划见[进度安排](docs/进度安排.md)。

---

## 1. 组员名单与分工

| 姓名 | 学号 | GitHub | 角色 | 负责模块 | 主要文件 |
|------|------|--------|------|----------|----------|
| 李翔宇 | 241250093 | [hardtosleep](https://github.com/hardtosleep) | A | Agent 核心循环、终止判定、检索工具集成、集成与发布 | `src/agent.py`、`src/termination.py`、`src/tools.py` |
| 唐一心 | 241250061 | [tang-yixin](https://github.com/tang-yixin) | B | 文档分块、BM25 检索、工具接口与提示词 | `src/rag/chunking.py`、`src/rag/retriever.py`、`src/prompt.py`、`prompts/` |
| 周浩文 | 241250118 | [Wcolumbina](https://github.com/Wcolumbina) | C | LLM 客户端、配置、文档解析与索引构建入口 | `src/llm_client.py`、`src/config.py`、`src/rag/loaders.py`、`src/build_index.py` |
| 赵子鸣 | 241250036 | [Morris-Morris-Mo](https://github.com/Morris-Morris-Mo) | D | 轨迹与来源输出、评测框架、实验与文档 | `src/trace.py`、`src/metrics.py`、`src/run_eval.py`、`eval/`、`examples/docs/`、`README.md` |

各角色只在自己的分支提交（`feat/agent-loop` / `feat/retrieval` / `feat/llm-loader` / `feat/eval-docs`），通过 PR 合入 `main`，保证提交记录可对应到人。

## 2. 选题背景与动机

大语言模型能读能写，但单次调用有两个硬伤：拿不到你私有的资料，也不会做确定性计算。Agent 范式通过工具调用与多轮循环把模型变成「能分步完成任务的决策体」，而 ReAct（Yao et al., 2022）是这套机制最经典的骨架——模型每轮交替产生推理痕迹（Thought）与结构化动作（Action），执行后把观察结果（Observation）回灌上下文，再决定下一步。

本项目的落点是**本地文档问答**：用户把自己的课程资料、项目文档放进目录，系统建立索引，Agent 自己决定查几次、查什么，最后给出带来源编号的答案。这样做的原因很实在——只做「计算器 + 模拟天气」的 toy Agent，跑通之后没人会真的用它；而「问自己的资料」是能用起来的场景，也能把 Agent 的三个难点同时暴露出来：什么时候该查、查到什么算够、查不到怎么办。

RAG（Retrieval-Augmented Generation）在这里的含义很朴素：先从文档里找出与问题相关的片段，再把片段交给模型生成有依据的回答。文档内容不训练进模型，改一行字重建索引即可生效。

## 3. 与已有 toy ReAct 实现的差异

本选题属于课程常见方向，为避免与同类项目雷同，本项目确立四条差异化设计：

1. **手写核心循环**。不使用编排框架，循环状态机、prompt 拼接、终止判定、BM25 检索均为自研代码。代价是要自己处理格式容错、异常隔离与索引读写，收益是每个决策点都能单测。
2. **真正可用的检索层**。不是把几段预设文本塞进常量列表，而是完整实现「解析 → 分块 → 索引 → 检索 → 相邻上下文」链路，支持 `.md` / `.docx` / `.pdf` 三种格式，解析失败会明确报错而不是静默跳过。
3. **可核对的来源，且由程序校验**。来源编号 `[S1]` 由程序发放，模型只能使用已发出的编号；答案生成后由 `CitationRegistry` 校验，虚构编号单独记录并计入指标（`虚构来源编号数`）。这一条是「来源展示」和「来源可信」的分界线。
4. **失败模式分类学**。定义 10 类失败模式，用真实轨迹逐条核对（见 `eval/failure_taxonomy.md`），其中 F8 来源虚构、F9 无来源结论、F10 检索词不当是接入 RAG 后新增的三类。程序生成候选标签，双人标注结果单独报告。

ReAct 机制本身引用 Yao 等人 2022 年的论文，本项目将其定位为基线方法；BM25 引用 Robertson & Zaragoza 的经典综述。原创部分在检索接入方式、来源校验、观测与失败分析。

## 4. 系统设计与架构

```text
┌───────────────────────────────────────────────┐
│  交互层  cli.py / run_eval.py / build_index.py │
├───────────────────────────────────────────────┤
│  控制层  agent.py（状态机）· termination.py     │
├───────────────────────────────────────────────┤
│  能力层  prompt.py · tools.py · memory.py       │
│          builtin_tools.py                      │
├───────────────────────────────────────────────┤
│  检索层  rag/loaders.py · chunking.py          │
│          retriever.py（BM25）· citation.py      │
├───────────────────────────────────────────────┤
│  接口层  llm_client.py（OpenAI 兼容，可配置）    │
├───────────────────────────────────────────────┤
│  支撑层  trace.py · config.py · metrics.py      │
└───────────────────────────────────────────────┘
```

模块职责与接口契约：

| 模块 | 职责 | 对外接口 |
|------|------|----------|
| `agent.py` | 循环状态机、上下文组织、来源校验 | `Agent.run(question)` |
| `termination.py` | 四类终止条件集中判断 | `check(state)` |
| `prompt.py` | 模板渲染、工具清单注入、知识库状态、历史拼接 | `build_messages(state, registry, retriever)` |
| `tools.py` | 注册、Schema 校验、执行、超时与异常隔离、检索工具 | `ToolRegistry.execute(name, args)` |
| `builtin_tools.py` | 计算器、单位换算、离线演示天气的具体实现 | `calculator / unit_convert / weather_mock` |
| `rag/loaders.py` | 解析 md/txt/docx/pdf，保留章节与页码 | `load_document(path)` |
| `rag/chunking.py` | 按章节与长度切块，编号稳定可复现 | `chunk_document(doc)` |
| `rag/retriever.py` | 分词、BM25 打分、相邻片段读取、索引读写 | `DocIndex.search / read_context` |
| `rag/citation.py` | 发号、校验、展开来源清单 | `CitationRegistry.issue / validate` |
| `llm_client.py` | 多后端适配、重试、token 统计 | `client.chat(messages)` |
| `trace.py` | 逐步写 JSONL、离线读取 | `TraceWriter.write(**record)` |
| `metrics.py` | 汇总指标、生成 Markdown 表 | `summarize(records)` |

接口约束：模块之间只通过 `AgentStep` / `ToolSpec` / `ToolResult` / `Chunk` 四个数据结构交互，任一模块不得直接读写另一模块的私有状态。检索层不感知 Agent 循环，也不调用模型——这条约束让检索可以脱离 LLM 单独测试。

## 5. 核心机制

### 5.1 循环状态机

| 状态 | 含义 | 后继 |
|------|------|------|
| `INIT` | 接收问题，初始化上下文 | `THINK` |
| `THINK` | 调用 LLM，产出结构化输出 | `ACT` / `FINISH` / `RETRY` |
| `ACT` | 校验并执行工具 | `OBSERVE` |
| `OBSERVE` | 观察结果回灌上下文 | `THINK` |
| `RETRY` | 解析失败，附带错误信息重试 | `THINK` |
| `FINISH` | 输出答案、校验来源、终止 | 终止 |

状态机写成显式循环而不是递归：每一步都能落盘、能单测、能在任意一步中断后复盘。循环体只做四件事——判定是否终止、拼 prompt、调模型、解析并执行动作；策略判断全部下沉到 `termination.py`、`prompt.py`、`tools.py`、`rag/citation.py`，循环本身不含业务规则。

`RETRY` 在实现上是解析失败后 `continue` 回到循环顶部：失败信息作为一条 `AgentStep` 写进历史，下一轮 `build_messages` 会把它渲染成「输出格式错误，已提示重试：<原因>」，模型据此修正。错误信息回灌比直接抛异常更接近真实 Agent 的行为，也让格式合规率成为可统计的指标。

每次 `Agent.run()` 新建一个 `CitationRegistry`，检索工具从它领编号，因此上一题发出的 `S1` 不会泄漏到本题。

### 5.2 四类终止条件

| 条件 | 判定 | 可调参数 |
|------|------|----------|
| 正常完成 | LLM 输出含 `final_answer` | — |
| 步数耗尽 | `step >= MAX_STEPS` | `MAX_STEPS`（默认 8） |
| 连续解析失败 | `parse_error_count >= MAX_PARSE_ERRORS` | `MAX_PARSE_ERRORS`（默认 3） |
| 循环停滞 | 连续 N 轮同 Action 同 Action Input | `MAX_SAME_ACTION`（默认 2） |

四个条件集中在 `termination.check()` 一处判断，判定顺序即优先级：已有答案 → 步数耗尽 → 连续解析失败 → 循环停滞。三个阈值都从 `.env` 读进 `Config`（见 `.env.example`），改阈值不用改代码。

几点实现细节：

- **解析失败不消耗步数**。格式错误只累加 `parse_error_count`，`step` 不动；否则一个格式失控的模型会同时触发两条终止条件，归因时分不清是「跑不动」还是「说不清」。
- **停滞按动作签名判定**。签名是 `(action, json.dumps(action_input, sort_keys=True))`，同工具不同参数不算停滞，参数顺序不同也不算。
- **LLM 调用异常单独成一类终止**（`llm_error`）。网络重试在 `llm_client` 内部完成且不计入步数，避免把网络抖动误判成推理失败。
- **`final_answer` 为空串不算正常完成**。空答案会被判为解析失败并回灌，避免模型用一次空回答提前终止。

### 5.3 输出协议

模型每轮必须返回单个 JSON 对象：

```json
{"thought": "这一步的推理", "action": "工具名", "action_input": {"参数名": "参数值"}}
```

或

```json
{"thought": "得出答案的依据", "final_answer": "给用户的答案 [S1]"}
```

解析失败不抛异常，而是把错误信息作为新一轮反馈喂回模型，并计入 `parse_error_count`。

解析容错范围（`parse_structured_output`，成员 A 负责）：多段 ```json 围栏、决策前后夹带解释文字、
JSON 前后各有一段示例、尾随逗号、`thought` 写在 JSON 外面、`action_input` 被写成 JSON 字符串。
实现上是从每个 `{` 起点用 `JSONDecoder.raw_decode` 扫描，取**最后一个**带 `action` 或 `final_answer`
的对象——必须带这两个字段之一，否则 `{"meta": {"action": ...}}` 这类嵌套结构会把内层对象误当成决策；
取最后一个是因为模型的真实决策总在思考与示例之后。

不做的事：既没有 `action` 也没有 `final_answer` 一律判失败，不猜测缺失字段；`action_input`
不是对象（且不是合法 JSON 字符串）判失败。容错只放宽「怎么写」，不放宽「写没写」。

答案里的来源编号由 `CitationRegistry.validate()` 校验。识别范围是括号内的编号，
`[S1]`、`[S1][S2]`、`[S1, S2]`、`[S1、S2]`、`【S1】` 都认，裸写的 `S1` 不认
（正文里的型号、章节号不该被算成引用）。有效编号展开成来源清单，无效编号单独记为虚构来源并计入指标。

实测状态（2026-12-22，`qwen4-max`，113 次真实运行）：JSON 解析失败 0 次、虚构来源编号 0 次。
也就是说上述容错路径在真实模型上从未被触发，目前只由 `tests/test_agent_loop.py` 覆盖；
这组数据来自 [16 题初测](docs/ablation_by_A.md)，与第 7 节的正式实验分开统计。

### 5.4 文档检索链路

文档准备：

```text
data/docs/ 或 examples/docs/
    ↓  loaders.py   按格式解析，保留章节（md/docx）与页码（pdf）
    ↓  chunking.py  先按章节切，再按长度切，片段间保留 80 字重叠
    ↓  retriever.py 分词 + 建 BM25 统计量
    ↓  data/index/chunks.jsonl + meta.json
```

提问阶段：

```text
问题 → Agent 选择动作 → search_docs 命中片段（附 source_id）
     → 片段不够则 read_context 读相邻片段，或换关键词再检索
     → 基于片段作答并标注 [S1]
     → 程序校验编号是否真实存在，写入轨迹与结果
```

索引入口支持两种模式：不带参数时**整体重建**；加 `--incremental` 时按文件内容 sha256
比对，只重新解析新增或改动过的文件，未变文件复用已有片段，`meta.json` 的 `sources` 字段
保存路径、`doc_id`、指纹与片段数。分块参数、BM25 参数或分词器变了会拒绝增量并提示整体重建，
避免同一份索引混进两种切分口径。索引目录默认被 `.gitignore` 排除，因为它可以随时重建。

**分块参数为什么保持 500/80 不改**：离线对比 `chunk_size` 300/500/800 × `overlap` 0/80 六组，
三份示例资料按章节切分后都装得下最小长度，六组产出完全相同的 16 个片段，
Recall@3 与证据覆盖@3 均为 98.33%、MRR 1.00、平均首命中排名 1。
这说明**当前资料无法区分参数优劣，不说明 500/80 最优**，所以不加标题加权与同义词扩展，
也不动冻结后的实验口径。唯一已知缺口是 D15 的一条证据排第 4，
Agent 可用 `read_context` 与改写查询补足。详见 [检索链路结论与失败归因](docs/retrieval_failure_analysis.md)。

### 5.5 为什么用 BM25 而不是向量检索

BM25 是词面匹配算法，处理同义表达的能力有限，但它有三个当下更重要的优点：不需要训练、不需要 GPU、分数可解释——检索不到时能直接看到是哪个词没匹配上。第一版的目标是把「导入—检索—回答—来源」闭环做扎实，向量检索列入后续工作。

实现上自己写 BM25（公式只有一屏，`k1=1.5`、`b=0.75`），中文分词交给 jieba；jieba 缺失时退化为字符二元组，功能不中断但检索质量下降。

### 5.6 工具

| 工具 | 功能 | 数据来源 |
|------|------|----------|
| `search_docs` | 按关键词检索片段，返回 source_id 与 chunk_id | 本地 BM25 索引 |
| `read_context` | 读取指定片段前后相邻片段 | 本地 BM25 索引 |
| `calculator` | 数学表达式求值 | 内置 AST 白名单，禁止函数调用 |
| `unit_convert` | 温度 / 距离换算 | 内置换算规则 |
| `weather_mock` | 城市天气查询（演示项，可通过 `ENABLE_DEMO_TOOLS=false` 关闭） | 本地固定数据表 |

`weather_mock` 刻意使用本地固定数据而非真实网络 API：评测必须可在任何网络环境下复现，外部接口抖动会把模型能力问题和网络问题混在一起。

## 6. 环境依赖与运行

### 6.1 依赖

Python 3.10+。

```bash
pip install -r requirements.txt
```

`LLM_BACKEND=mock` 时无需任何 API 密钥即可跑通 demo 与全部单测。只导入 `.md` 时不装 `python-docx` / `pypdf` 也能建立索引。

### 6.2 配置

```bash
cp .env.example .env
# LLM_BACKEND=mock       离线跑通用，无需密钥
# LLM_BACKEND=openai     接真实服务，需填 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
```

`.env` 已在 `.gitignore` 中排除，切勿把密钥写进代码或提交。

`MAX_TOKENS` 决定单次输出上限，`0` 表示不传、走服务端默认。消融实验要求各组
`max_tokens` 一致（否则跨服务商的默认上限差异会混进结论），因此本组统一固定为 `1024`。

### 6.3 建立索引

```bash
# 用仓库自带的示例资料跑通（3 个文件 / 16 个片段）
python -m src.build_index --input examples/docs --output data/index

# 导入自己的资料：把文件放进 data/docs 后执行
python -m src.build_index

# 增量更新：只重建新增或改动过的文件（首次需先整体重建一次以写入指纹）
python -m src.build_index --incremental
```

输出逐文件列出成功/复用/跳过与原因。不支持的类型、旧版 `.doc`、扫描版 PDF 都会给出明确提示，
不会静默当作导入成功。增量模式额外打印复用/新增/更新/移除计数；
换分块参数或分词器时会明确拒绝，要求用当前参数整体重建。

### 6.4 运行

```bash
# 单题：文档问答（离线 mock 后端，开箱可跑）
python -m src.cli --question "根据资料，项目需要提交哪些内容？" --verbose

# 单题：接真实模型
python -m src.cli --question "ReAct 循环包含哪几个阶段？" --verbose

# 批量评测（生成 results/metrics.csv 与 results/summary.md）
python -m src.run_eval --dataset eval/dataset.jsonl

# 以下命令分别对应离线冒烟、正式五组、纯检索对比、引用核查与失败候选汇总
python scripts/run_ablation.py --mock --limit 2
python scripts/run_ablation.py --workers 8
python -m src.retrieval_eval
python scripts/audit_evidence.py
python scripts/annotate_failures.py --results-dir results

# 单元测试
pytest tests/ -q
```

完整评测需要先建索引，再在本地 `.env` 中配置 `LLM_BACKEND=openai`、服务地址、模型名及该服务对应的密钥。示例文件的地址来自早期第三方实验，切换服务时请同时更换地址和密钥。首次运行建议用 `--limit 1` 和独立输出路径验证单题。真实调用按服务商规则计费。

`scripts/run_ablation.py` 默认串行，`--workers 8` 在每组内最多并行 8 题。每个工作线程独立持有 Agent。真实结果保存在 `results/A1` 至 `results/A5`，模拟结果在 `results/mock`。脚本逐题保存记录，中断后使用同一命令加 `--resume`。若题集、模型、生成参数、提示词或索引内容改变，请指定新的 `--results-dir`。结果中同时保留题目 ID 和运行 ID，便于对应 `traces/<组>/<运行 ID>.jsonl`。请勿提交密钥、完整轨迹或私人文档。

`--verbose` 会打印每一步的思考、动作、观察与检索命中，并在答案后列出可核对的来源：

```text
来源：
  [S1] 01-大作业提交要求摘要.md · 课程大作业提交要求摘要 / README 需要包含的内容 · d01-c004
```

### 6.5 切换后端

| 后端 | `LLM_BASE_URL` | 示例模型 |
|------|----------------|----------|
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` |
| Qwen | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus` |
| GLM | `https://open.bigmodel.cn/api/paas/v4` | `glm-4-flash` |

切换只改 `.env` 三项，同时设置 `LLM_BACKEND=openai`。评测报告必须注明所用模型与运行日期，否则结果不可比。
12/22 初测用 `qwen4-max`（第三方中转），12/29 正式实验用 PackyAPI 的 `gpt-6.1-sol`；
`.env.example` 保留的是初测配置，复现第 7 章数字时须按第 7 章注明的后端另填三项。

## 7. 实验结果

2026 年 12 月 29 日，使用 PackyAPI 的 OpenAI 兼容接口，请求模型 `gpt-6.1-sol`。固定温度 0、单次输出上限 1,024 token、检索前 5 个片段、分块 500 字、重叠 80 字。五组各跑同一份 45 题，每题一次，组内最多 8 题并发。服务端实际路由以服务商记录为准。12 月 22 日的 Qwen 小样本使用了不同的题集和判定规则，另见[初测记录](docs/ablation_by_A.md)。

| 组别 | 关键词通过 | 严格通过 | 严格通过率 | 正常完成 | 引用合规 | 平均工具步数 | 每题 token |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 完整配置，5 步 | 44/45 | 44/45 | 97.78% | 45/45 | 20/20 | 1.29 | 4,064.18 |
| A2 最多 3 步 | 38/45 | 38/45 | 84.44% | 39/45 | 19/20 | 1.27 | 3,790.93 |
| A3 最多 8 步 | 44/45 | 44/45 | 97.78% | 45/45 | 20/20 | 1.27 | 4,079.53 |
| A4 关闭示例，5 步 | 45/45 | 45/45 | 100.00% | 45/45 | 20/20 | 1.36 | 2,794.98 |
| A5 关闭检索，5 步 | 26/45 | 24/45 | 53.33% | 45/45 | 0/20 | 0.60 | 2,300.42 |

- **检索决定了文档题能否得到有依据的回答。** 20 道必引题中，A1 全部通过关键词检查，A5 只有 B05 通过，且无有效来源。A1 的严格通过率比 A5 高 44.44 个百分点。关检索后无法取得来源编号，因此另外报告两组全题关键词通过率差距 40.00 个百分点。
- **3 步组有 6 题未输出答案。** D15 依次执行 `search_docs → read_context → search_docs` 后触及上限，来不及生成答案。U05 完成两次天气查询和一次求平均后也被终止，基线还执行了华氏换算。8 步组与 5 步组的通过题数相同。
- **关闭示例后每题 token 减少约 31.2%。** 五组未出现 JSON 解析失败。A4 多通过的一题 D07 源于拒答措辞差异，单次实验不足以判断提示示例会降低回答质量。
- **有效编号不能保证证据完整。** 基线 20 题都有有效引用，19 题覆盖全部标注证据。D15 的回答引用了工具清单和提交要求，未引用作为查找起点的索引章节。A5 的 D16 在本题从未发号的情况下引用了 `[S1]`。

共记录 225 条轨迹和 479 次有效模型响应，输入 736,356 token、输出 29,996 token。五组筛出 30 条待核查记录，含 6 条步数耗尽、1 条虚构编号、20 条必引题无编号及 3 条关键词漏判候选。多数无编号记录属于关闭检索后的明确拒答。详见[结果与轨迹复核](docs/experiment_review.md)。复核标注由 AI 按两套判据双遍判断并仲裁（见[标注记录](docs/标注记录.md)），30 条定稿为 OTHER 20、F7 6、OK 3、F8 1，双遍一致率 33.3%。

### 7.1 题集与评分

[45 题明细](docs/dataset.md)包括单文档 12 题、跨文档 8 题、资料未提供答案 5 题、单工具 8 题、多步 6 题，以及 6 道能力边界题。20 道有资料依据的文档题要求引用。对 5 道无答案题和 6 道能力边界题，答复应明确指出限制。

| 指标 | 规则 |
|---|---|
| 关键词通过 | 非空回答须命中全部关键词组，组内用竖线分隔可替代写法。先做 NFKC、大小写及空白归一化，纯数字关键词额外检查数值边界。 |
| 严格通过 | 关键词通过，没有虚构的来源编号，且需来源的题至少有一个本次发放的编号。 |
| 引用合规率 | 20 道需来源题中满足上述引用规则的比例，包含未作答的题。 |
| 证据覆盖 | 将答案实际引用的片段与 [39 条标注证据](eval/retrieval_gold.jsonl) 逐项比对。完整覆盖要求一道题的每条标注都有对应片段。 |
| 可答题口径 | 沿用初测命名，分母 39 题，排除 6 道 X 系列题，仍包含 5 道资料无答案题。 |
| 正常完成 | 收到有效的最终回答。正确拒答、错误回答和回答正确均可能正常结束。 |

### 7.2 误判与复核

关键词匹配可能漏掉同义表达，也可能放过数值对应错误或否定关系错误。来源编号存在也不能证明其支持全部结论。评测后保留原始分数，复核记录单独报告。

以固定种子 `20261205` 在每组抽取同样的 9 题，便于跨组配对。五组共 45 条抽查记录，覆盖 9 道不同题目。逐组填写 `results/A*/review_sample.csv` 的 `human_correct`，再按[标注说明](eval/failure_taxonomy.md)独立核查轨迹、仲裁分歧。运行 `python scripts/annotate_failures.py --results-dir results` 生成 `eval/labels.csv` 和 `results/review_summary.md`。空白人工字段不参与一致率和误判率统计。

数据与人工列是否齐备可用 `python scripts/check_review_inputs.py` 检查，收尾步骤见[标注收尾操作单](docs/标注收尾操作单.md)。正式实验原始结果已随 `8a96960` 入库：五组各 45 行逐题结果、45 条抽查记录、225 条轨迹，以及 30 条失败候选主表；`python scripts/build_annotation_worksheet.py` 会把候选轨迹摊成[标注工作表](docs/标注工作表.md)（不含自动判定列）。复核标注由 AI 按两套判据双遍判断并仲裁（过程与局限见[标注记录](docs/标注记录.md)），不是两名组员的人工独立标注：45 条评分抽查全部填完，**误判率 0.0%**（39 对、6 错，与自动判定一致）；30 条候选双遍**一致率 33.3%**（一致 10、分歧 20 已全部仲裁），定稿 OTHER 20、F7 6、OK 3、F8 1。空白人工字段不参与统计。

## 8. 局限性与后续工作

- **检索算法**：BM25 只做词面匹配，同义表达、跨语言提问检索不到。向量检索需要额外依赖与嵌入模型，列入后续工作。
- **索引更新**：支持按文件内容指纹增量重建（`--incremental`），但参数或分词器变化时必须整体重建；`doc_id` 只递增不复用，多次增量后编号会变大。资料量大时整体重建耗时仍会上升。
- **文件格式**：不支持旧版 `.doc`、扫描件 OCR、图片内容与复杂公式；解析不到正文会报错跳过。
- **来源校验的边界**：程序只校验「编号是否存在」，不保证答案忠实于原文。编号有效不等于结论正确，这一点在 README 与设计文档中都写明，不做过度承诺。
- **判定口径**：答案对错用关键词匹配，只能粗粒度衡量，无法区分「答案对但表述差」与「答案错」。
- **标注方式**：30 条失败候选与 45 条评分抽查由 AI 按两套判据双遍判断并仲裁，不是两名组员的人工独立标注；同一模型判断可能低估真实分歧，过程与口径见[标注记录](docs/标注记录.md)。
- **短期记忆**：仅做窗口截断，未引入长期记忆。
- **后续可做**：向量检索与混合检索、增量索引、来源片段高亮、置信度校准与自适应终止、轨迹可视化面板。

## 9. 参考资料

1. Yao, S. et al. **ReAct: Synergizing Reasoning and Acting in Language Models**. arXiv:2210.03629, 2022. https://arxiv.org/abs/2210.03629
2. Lewis, P. et al. **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks**. arXiv:2005.11401, 2020. https://arxiv.org/abs/2005.11401
3. Robertson, S., Zaragoza, H. **The Probabilistic Relevance Framework: BM25 and Beyond**. Foundations and Trends in Information Retrieval, 2009.
4. Schick, T. et al. **Toolformer: Language Models Can Teach Themselves to Use Tools**. arXiv:2302.04761, 2023. https://arxiv.org/abs/2302.04761
5. Shinn, N. et al. **Reflexion: Language Agents with Verbal Reinforcement Learning**. arXiv:2303.11366, 2023. https://arxiv.org/abs/2303.11366
6. Wang, X. et al. **Self-Consistency Improves Chain of Thought Reasoning in Language Models**. arXiv:2203.11171, 2022. https://arxiv.org/abs/2203.11171
7. OpenAI. Function Calling / Tool Calling API 文档，用于确定工具 Schema 与结构化输出格式。

## 10. 开源代码与许可证

- 本项目核心循环、检索与来源校验均为自研实现，未复制任何现有 Agent 框架代码。
- 第三方依赖：`openai`（Apache-2.0）、`python-dotenv`（BSD-3-Clause）、`jsonschema`（MIT）、`jieba`（MIT）、`python-docx`（MIT）、`pypdf`（BSD-3-Clause）、`pytest`（MIT）。实际许可证以各库发布版本为准。
- 模型服务按各家服务条款使用，本项目不对模型权重主张任何权利。
- `examples/docs/` 中的示例资料为本组自撰，可公开分发；用户自行导入的资料与生成的索引不纳入仓库。
- 本项目代码以 MIT 许可证发布，见 `LICENSE`。

## 11. 复现命令汇总

```bash
git clone https://github.com/hardtosleep/ReAct-Toy-Agent.git && cd ReAct-Toy-Agent
pip install -r requirements.txt
cp .env.example .env                       # 保持 LLM_BACKEND=mock 可离线验证
python -m src.build_index --input examples/docs --output data/index
python -m src.build_index --input examples/docs --output data/index --incremental  # 可选：只重建变化文件
pytest tests/ -q
python -m src.cli --question "根据资料，项目需要提交哪些内容？" --verbose
python -m src.run_eval --dataset eval/dataset.jsonl
python scripts/check_review_inputs.py         # 核对实验数据与人工标注列
python scripts/build_annotation_worksheet.py # 生成 30 条候选的人工标注工作表
```
