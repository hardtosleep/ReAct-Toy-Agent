# 检索模块互审（成员 A）

本次互审基于主分支 `c5d74c6`，只读 B 负责的 `src/rag/retriever.py`、`src/rag/chunking.py`、`src/prompt.py`，
不改这三个文件。每条都给出复现方式，结论供 B 判断是否修，不在 A 的分支里代改。
本次互审同时在 A 自己的责任田内修了两处（见文末「A 侧已修」），与 B 的文件不重叠。

## R1（契约不一致）：相邻上下文的长度上限有两套，其中一套是死常量

`src/rag/retriever.py:28` 定义了 `MAX_CONTEXT_CHARS = 2000`，全文件再无引用；
`src/tools.py` 的 `read_context` 里硬编码 `2400`。设计文档 5.3 写的也是 2400 字符。
于是「相邻上下文最多读多少字」这件事，检索层常量、工具层实现、文档三处不一致，
以后谁改上限都要同时改两个文件，漏一处就出现「代码说的和文档说的不一样」。

复现：

```bash
grep -n "MAX_CONTEXT_CHARS" src/rag/retriever.py   # 只有第 28 行的定义
grep -n "2400" src/tools.py                        # 工具层自己写死
```

建议：二选一。要么 `tools.py` 从 `retriever` 导入该常量（并把值改成 2400，与文档一致），
要么删掉这个没人用的常量，在 `tools.py` 里保留唯一的 2400 并写明依据。

## R2（静默丢数据）：分块超过上限后直接截断，不给任何提示

`src/rag/chunking.py` 的 `emit()` 在 `len(chunks) >= MAX_CHUNKS_PER_DOC` 时直接 `return`，
函数末尾再 `return chunks[:MAX_CHUNKS_PER_DOC]`。超过 2000 片段的文档，后半部分正文
既不进索引，也不进 `LoadedDoc.warnings`，`BuildReport` 也没有对应字段。
`build_index` 仍会把该文件报成「成功」，用户以为整份资料都导入了，实际只导了前半份。

这与解析层「绝不静默跳过」的原则相反——`loaders.py` 开头就写明「导入成功但没内容比直接报错更难排查」，
分块层的截断恰好制造了这种状态。

复现（把上限临时调到 3）：

```python
import src.rag.chunking as C
from src.rag.chunking import chunk_document
from src.rag.loaders import Block, LoadedDoc

C.MAX_CHUNKS_PER_DOC = 3
doc = LoadedDoc(doc_id="d01", document="t.md", path="t.md",
                blocks=[Block(text=f"第{i}段正文内容，需要足够长才能通过检查。") for i in range(1, 9)])
chunks = chunk_document(doc, max_chars=80, overlap=0)
print(len(chunks), doc.warnings)   # 3 []，第 2、3、5、6、8 段内容消失且无提示
```

建议：`chunk_document()` 返回值带上是否截断的标记，或在 `LoadedDoc.warnings` 追加
「文档过长，仅索引前 N 个片段，共丢弃 M 字符」，让 `build_index` 能报出来。

## R3（成本与需求缺口）：历史观察全文重发，没有窗口截断

`src/prompt.py:28` 的 `render_state()` 把 `state.history` 的每一条 observation 原文拼进 user 消息，
不设窗口也不设字符预算。一次 `search_docs` 默认返回 5 个片段（`chunk_size=500`），
再加一次 `read_context` 最多 2400 字符，第 2 步的 prompt 里就带着这两份原文；
每多一步，前面所有原文都要重发一遍。

设计文档把 FR-07「保留最近 N 轮，超出按窗口截断」列为 P1，`src/memory.py` 也确实存在，
但 `Agent.__init__` 的 `use_memory` 默认 `False`，`build_messages()` 也没有任何地方用到它——
也就是说窗口截断目前完全没有生效。

这直接影响 NFR-03（成本控制）和 7.2 的「平均 token 消耗」指标：token 随步数近似线性增长，
而步数上限默认是 8。

复现：把 `build_messages` 的输出打出来，看 `len(messages[-1]["content"])` 随步数的增长。

建议：给历史渲染加一个字符预算（比如保留全部 thought/action，但 observation 只留最近 N 条全文、
更早的压成一行摘要并注明「已截断」），或者把 `memory.py` 真正接进 `build_messages()`。
注意截断必须保留来源编号，否则模型会丢掉已经拿到的 `[S1]`。

## 观察（未复现问题，供 B 判断）

`BM25.scores()`（`src/rag/retriever.py:122`）对 `query_tokens` 不去重，查询里重复出现的词会累加得分。
`tokenize()` 也不去重（「python-docx 解析 .docx 文件」会产出两个 `docx`）。
这会让含重复词的片段排名偏高。属于设计取舍而非错误，如果要改，建议在 `tokenize()` 出口去重，
这样检索和 `matched_terms()` 两处行为一致。

## A 侧已修（与 B 的文件不重叠）

1. `src/agent.py` 的 `parse_structured_output()`：原来只取第一段 ```json 围栏、并用「第一个 `{` 到最后一个 `}`」
   定位 JSON，模型先复述协议示例再给决策时会把两段拼成非法文本直接解析失败。改为逐个 `{` 用
   `raw_decode` 扫描、取最后一个带 `action`/`final_answer` 的对象，并补了尾随逗号、
   `thought` 写在 JSON 外、`action_input` 写成 JSON 字符串、空 `final_answer` 几类容错。
   新增 8 条单测在 `tests/test_agent_loop.py`。
2. `src/rag/citation.py` 的 `extract()`（校验规则由 A 负责）：原来只认紧邻方括号的单个编号，
   `[S1, S2]`、`[S1、S2]`、`【S1】` 三种写法完全不被识别，等于既漏记有效来源（压低引用有效率），
   也漏记虚构编号（压低虚构来源数）。改为先取括号组、再在组内取编号，裸写的 `S1` 仍不认。
   新增单测 `test_citation_extract_accepts_common_markup_forms`。

## 验证

- 全量单测：153 项通过、2 项失败。失败仍是 `tests/test_config_env.py` 的两条配置读取用例，
  即 B 在 `docs/retrieval_followup.md` 已记录的 dotenv 契约问题，属 C 的责任范围，未新增失败。
- 上述 R1–R3 均未修改 B 的文件，仅记录与复现。
