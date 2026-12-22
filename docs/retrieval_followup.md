# 检索后续验证与解析模块互审

本次工作基于主分支 `51b7773`（已合入解析模块 PR #2），不改变正式题集、原有 gold 或默认检索参数。候选题、合成边界案例与正式评测分别管理。

## 候选题与证据

`eval/candidates/retrieval/questions.jsonl` 和 `gold.jsonl` 提供 B 的 8 道候选题：4 道 `doc_single`、4 道 `doc_multi`，每题均附关键词、来源要求、原文证据和审核备注。

跨文档候选 B05–B08 的证据均来自两份资料，但跨文档不意味着必须调用两轮检索。B01、B02 与既有 D01、D04 主题重叠，需 D 去重或改写，不能把 8 题直接当作净新增题数。关键词判定仍需复核，尤其数值属性对应与否定句，不能仅凭命中词语认定回答正确。

```bash
python -m src.retrieval_eval --dataset eval/candidates/retrieval/questions.jsonl --gold eval/candidates/retrieval/gold.jsonl --output results/retrieval/candidates/details.json --report results/retrieval/candidates/summary.md
```

候选题六组均得到 16 个片段，Recall@3、证据覆盖@3、MRR 均为 1.0000。这只说明这些候选问题的标注证据容易检索，不代表真实模型问答准确率，也不证明泛化能力。暂不合并到 `eval/dataset.jsonl`，等待 D 审核。

## 长章节与边界案例

`eval/fixtures/retrieval/` 包含自撰合成资料 `docs/boundary.md`、4 道验证问题及证据。资料不加入 `examples/docs`，避免改变现有 baseline 的输入。它覆盖长章节、多证据和独立章节，用于验证分块参数是否真正生效。

```bash
python -m src.retrieval_eval --docs eval/fixtures/retrieval/docs --dataset eval/fixtures/retrieval/questions.jsonl --gold eval/fixtures/retrieval/gold.jsonl --output results/retrieval/boundary/details.json --report results/retrieval/boundary/summary.md
```

| chunk_size | overlap | 片段数 | Recall@3 | 证据覆盖@3 | MRR |
|---|---|---|---|---|---|
| 300 | 0 | 5 | 1.0000 | 1.0000 | 1.0000 |
| 300 | 80 | 7 | 1.0000 | 1.0000 | 1.0000 |
| 500 | 0 | 3 | 1.0000 | 1.0000 | 1.0000 |
| 500 | 80 | 4 | 1.0000 | 1.0000 | 1.0000 |
| 800 | 0 | 3 | 1.0000 | 1.0000 | 1.0000 |
| 800 | 80 | 3 | 1.0000 | 1.0000 | 1.0000 |

测试同时比较片段内容指纹，确认长度与 overlap 都能改变实际切分，而非仅比较片段数。本批问题使用明确的证据词，尚未形成能区分检索质量的困难题；指标全满不能作为选出最优参数的依据，也不能与正式题集合并计算。

## D01 检索缺口分析

原问题为“根据资料，项目需要提交哪些内容？”。默认 500/80、jieba 0.42.1 下前五名为：

| 排名 | chunk | BM25 分数 | 内容 |
|---|---|---|---|
| 1 | d01-c004 | 4.8039 | README 所需内容，含组员名单 |
| 2 | d01-c005 | 3.9060 | 提交截止时间与评分 |
| 3 | d03-c003 | 2.3243 | 工具清单 |
| 4 | d01-c003 | 1.9250 | 提交形式为公开 GitHub 仓库链接 |
| 5 | d02-c004 | 1.8500 | 循环终止条件 |

第一条相关证据排第 1，所以 MRR=1；另一条 gold 排第 4，因此该题 Recall@3 与证据覆盖率均为 0.5。该查询匹配到的词为“根据、项目、提交、内容”，没有明确点出“公开、GitHub、仓库、链接”。现有标题重复入索引也参与了打分，此次未改变权重。

诊断查询“公开 GitHub 仓库 链接 提交”将 d01-c003 提到第 1（11.4076），但这是已知证据后的人工查询，不是经过验证的自动查询改写，不能作为改进后指标。原问题也可能被理解为只问 README 内容；需要 D 确认题意是否同时要求提交形式，必要时改写问题并按新版本重新评测。

暂不通过增加 top_k、改 gold 或手工改写正式问题掩盖缺口。下一步应在更完整的问题集上比较查询策略与证据覆盖，再决定是否改检索。

## 解析模块互审

### 已修复：PDF 跨页片段的页码归属

此前 `chunk_document()` 只在章节改变时结算片段。PDF 的章节名通常为空，两页短正文会合并到一个 chunk，而 `page` 被更新为最后一页，导致来源位置不准确。

本次在 `src/rag/chunking.py` 将页码变化也作为切分边界，跨页时不携带 overlap。`tests/test_retrieval_integration.py` 通过 PDF 解析接口验证两页正文分别生成两个片段，页码、正文和编号一致；并覆盖 overlap 为 0、80 的情形。另增加多级 Markdown 标题、Word 表格证据经过分块后可检索的集成验证。

### 待 C/A 处理：配置读取的两条路径不一致

`src/config.py` 的 `apply_env_file()` 在有 python-dotenv 时调用无参数 `load_dotenv()`，缺少该库时则读取当前目录 `.env`。改变工作目录后，前者可能按调用文件位置找到项目配置，后者按当前目录读取，导致行为不一致。

已有 `test_apply_env_file_sets_missing_variables`、`test_load_config_reads_dotenv` 在基线与本分支均失败。建议 C 明确 `.env` 的查找契约，再统一两条路径和测试。此问题不阻塞纯检索验证，但按现有“合并前全量测试通过”要求，应在集成验收前解决。

### 待 C/B 对齐：解析预检与实际建索引的扫描规则不同

`src/build_index.py` 的 `_discover()` 仅由 `--parse-only` 使用，会跳过隐藏目录；实际建索引调用 `DocIndex.build()`，后者仍直接递归扫描全部文件。

复现：同一输入目录放置 `visible.md` 与 `.hidden/hidden.md`，预检只发现前者，实际索引却包含两者。建议 C 与 B 统一文件发现规则，确保预检通过的资料清单与实际输入一致；不在本 PR 中单方面修改共享扫描契约。

### 待 C 处理：Markdown 围栏结束条件过宽

`src/rag/loaders.py` 用 `^(```|~~~)` 匹配围栏，未记录起始字符和长度。例如四反引号包裹的 Markdown 示例内再出现三反引号，会提前关闭代码块，随后把示例内的 `#` 当成文档标题，污染章节与检索标题。

复现文本结构：四反引号开头 → 三反引号 python → `# Should stay code` → 三反引号 → 四反引号。实际解析的章节成为 `Should stay code`。建议 C 按围栏字符及起始长度匹配结束符，并补嵌套示例回归测试。

## 验证与交接

- 检索、解析及新增集成验证：54 项通过。
- 全量测试：144 项通过、2 项失败；失败仍为上述既有配置测试，未新增失败。
- 正式 16 题、现有 gold 和默认 500/80 保持不变；20 题 CP4 未标记完成。

由 D 复核候选题、去重并确认正式资料与 20 题版本；由 A/C 修复配置测试并确认真实模型单题验收（后端、模型、来源、token、耗时）。得到完整轨迹后，再分析“检索未命中 / 查询词不当 / 已检索到但生成错误”。
