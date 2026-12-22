# 离线检索评测使用说明

本阶段完成可独立运行的评测工具和现有 6 道有答案文档题的证据初稿，不依赖真实模型、API key 或 Agent。20 题尚未齐备，因此 CP4 仍待最终验收。

## 运行

按 README 配置项目依赖后，在项目根目录使用已安装依赖的 Python 解释器执行：

```bash
python -m src.retrieval_eval
```

输出 `results/retrieval/details.json` 和 `results/retrieval/summary.md`。每次在内存中重建六组索引，不要求事先运行 `build_index`，不读取或覆盖 `data/index`。运行产物由现有 `.gitignore` 排除。

要更新可提交的试跑报告，执行：

```bash
python -m src.retrieval_eval --report docs/retrieval_baseline.md
```

`--docs`、`--dataset`、`--gold` 可指定新的资料、题集和证据文件；`--output`、`--report` 可分开保存不同实验。命令退出码 0 表示生成成功，2 表示输入、证据映射或文件读写失败。不同资料版本、分词策略的结果应分别保存。

## 文件与标注约定

- `eval/dataset.jsonl`：沿用现有问题，不在本阶段改动题目或答案判定规则。
- `eval/retrieval_gold.jsonl`：按题目 ID 标注 `evidence`。每条包含 `document`（文件名）和 `quote`（完整原文子串），不是按检索结果反推 gold。
- `src/retrieval_eval.py`：直接以原始问题查询 `DocIndex.search`，评测自然语言查询的单轮检索，不使用模型改写关键词。
- `docs/retrieval_baseline.md`：6 题试跑表、指标定义和暂定结论。
- `results/retrieval/details.json`：六组每题的 gold chunk、逐条证据映射、完整正分排序、指标和输入/代码 SHA256，供 A、D 审核。

同一题的多条证据都是应覆盖的信息点。同一条证据可映射到多个重叠片段。映射要求完整 quote 位于同一 chunk 中；跨边界找不到时明确报错，应人工把长 quote 拆成可定位的短证据，再审查标注，不能静默删掉该题。当前按文件名定位，不支持资料目录中有重名文档。

所有 `doc_single`、`doc_multi` 题必须有标注，否则报错，避免漏标题目时悄悄缩小分母。`doc_no_answer` 不参与 Recall/MRR。新增题目时同步添加 gold，D 复核后才能作为正式评测。

## 验证

```bash
python -m pytest tests/ -q
```

`tests/test_retrieval_eval.py` 验证指标计算、未命中处理、证据映射、漏标检查、重复运行一致性和输出路径检查。

## 下一步交接

候选题、长章节案例、D01 分析及解析互审结果见 [检索后续验证](retrieval_followup.md)。候选与合成案例分别运行，不计入正式 CP4。

1. A 审查脚本与指标实现；D 审查证据与题目分类，尤其 D03、D06 的 `doc_multi` 标记是否符合预期。
2. 与 D 补齐、固定 20 道有答案文档题，记录对应资料版本。本次 6 题初稿不等于完成 20 题标注。
3. 当前资料太短，六组产生相同分块。要考察参数差异，需要长章节和边界案例；新增公开资料应先与 D 对齐，正式题集冻结后按新版本管理。
4. 重跑并给出正式 CP4 表，再决定是否改变默认参数或检索策略。现阶段保留 500/80。
5. 等 C 的真实后端及 D 的端到端评测就绪，再分析“检索不到 / 查询词不当 / 检索到但没读对”。

