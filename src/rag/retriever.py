"""检索器：分词、BM25 打分、相邻片段读取、索引读写。

为什么自己实现 BM25：
公式只有一屏（Robertson & Zaragoza, 2009），自己写能显式记录 k1/b 与分词策略，
也让索引文件里存的参数与实际打分逻辑不会脱节。引入 rank-bm25 反而多一个
需要对齐版本的依赖，收益不大。分词交给 jieba，中文分词不是本项目的重点。

为什么不用向量检索：
第一版目标是把「导入—检索—回答—来源」闭环做扎实。BM25 无需训练、无需 GPU、
分数可解释，出问题时能直接看到是哪个词没匹配上。向量检索列入后续工作。
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import DEFAULT_MAX_CHARS, DEFAULT_OVERLAP, Chunk, chunk_documents
from .loaders import LoadError, SUPPORTED_SUFFIXES, load_document

INDEX_VERSION = 1
BM25_K1 = 1.5
BM25_B = 0.75
MAX_CONTEXT_CHARS = 2000

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_+#.\-]*|\d+(?:\.\d+)?")

# 只过滤高频虚词与疑问词。内容词（项目、提交、格式）必须保留，
# 否则「哪些内容要提交」这类问题的检索会失效。
STOPWORDS = {
    "的", "了", "和", "是", "在", "有", "就", "不", "人", "都", "也", "很", "到", "说",
    "要", "去", "你", "我", "他", "她", "它", "会", "着", "看", "好", "这", "那",
    "什么", "怎么", "如何", "哪些", "哪个", "是否", "为什么", "以及", "但是", "如果",
    "我们", "你们", "他们", "一个", "这个", "那个", "自己", "可以", "需要", "请", "帮",
    "把", "被", "对", "从", "而", "但", "并", "其", "该", "与", "及", "或", "为",
    "上", "下", "中", "里", "吗", "呢", "吧", "啊", "多少", "几",
}

_jieba_ready = False
_jieba_available: bool | None = None


def _ensure_jieba() -> bool:
    """jieba 延迟初始化：只导 .md 且不装 jieba 时也能用字符二元组退化分词。"""
    global _jieba_ready, _jieba_available
    if _jieba_available is not None:
        return _jieba_available
    try:
        import jieba

        jieba.setLogLevel(60)  # 关掉首次构建词典时的日志噪声
        jieba.initialize()
        _jieba_available = True
    except Exception:  # noqa: BLE001 - 任何异常都退化为字符二元组
        _jieba_available = False
    _jieba_ready = True
    return _jieba_available


def tokenizer_name() -> str:
    return "jieba" if _ensure_jieba() else "char-bigram"


def tokenize(text: str) -> list[str]:
    """分词并去停用词。中文按 jieba 切；无 jieba 时退化为字符二元组。"""
    text = (text or "").strip()
    if not text:
        return []

    if _ensure_jieba():
        import jieba

        raw = jieba.lcut(text)
        tokens = [t.strip() for t in raw if t.strip()]
    else:
        # 退化分词：中文按字符二元组，英文数字按整词。检索效果弱于 jieba，但零依赖可用
        tokens = []
        for block in re.findall(r"[\u4e00-\u9fff]+", text):
            if len(block) == 1:
                tokens.append(block)
            else:
                tokens.extend(block[i : i + 2] for i in range(len(block) - 1))
        tokens.extend(_WORD_RE.findall(text.lower()))

    lowered = []
    for token in tokens:
        if not token or token in STOPWORDS:
            continue
        if _WORD_RE.fullmatch(token):
            lowered.append(token.lower())
        elif _CJK_RE.search(token) or token.isalnum():
            lowered.append(token)
    return lowered


class BM25:
    """标准 Okapi BM25。idf 用 log(1 + (N-df+0.5)/(df+0.5))，保证非负。"""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = BM25_K1, b: float = BM25_B):
        self.k1 = k1
        self.b = b
        self.N = len(corpus_tokens)
        self.doc_freqs = [Counter(tokens) for tokens in corpus_tokens]
        self.doc_len = [len(tokens) for tokens in corpus_tokens]
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        self.df: Counter = Counter()
        for freqs in self.doc_freqs:
            self.df.update(freqs.keys())
        self.idf = {
            term: math.log(1 + (self.N - freq + 0.5) / (freq + 0.5)) for term, freq in self.df.items()
        }

    @property
    def vocab(self) -> set[str]:
        return set(self.df)

    def scores(self, query_tokens: list[str]) -> list[float]:
        if not self.N:
            return []
        result = [0.0] * self.N
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, freqs in enumerate(self.doc_freqs):
                tf = freqs.get(term)
                if not tf:
                    continue
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[index] / (self.avgdl or 1))
                result[index] += idf * tf * (self.k1 + 1) / norm
        return result


@dataclass
class Hit:
    chunk: Chunk
    score: float
    source_id: str = ""

    def to_dict(self) -> dict:
        return {
            "source_id": self.source_id,
            "chunk_id": self.chunk.chunk_id,
            "document": self.chunk.document,
            "section": self.chunk.section,
            "page": self.chunk.page,
            "score": round(self.score, 4),
            "text": self.chunk.text,
        }


@dataclass
class BuildReport:
    files: list[dict] = field(default_factory=list)
    chunk_count: int = 0
    doc_count: int = 0

    @property
    def failures(self) -> list[dict]:
        return [item for item in self.files if not item["ok"]]

    @property
    def ok(self) -> bool:
        return self.doc_count > 0


class IndexLoadError(Exception):
    """索引缺失、为空或损坏。消息直接给用户，需要包含修复建议。"""


class DocIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        meta: dict | None = None,
        k1: float = BM25_K1,
        b: float = BM25_B,
    ) -> None:
        self.chunks = chunks
        self.meta = meta or {}
        self.k1 = k1
        self.b = b
        self._by_id = {c.chunk_id: c for c in chunks}
        self._by_doc: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in chunks:
            self._by_doc[chunk.doc_id].append(chunk)
        for group in self._by_doc.values():
            group.sort(key=lambda c: c.order)
        # 片段文本与章节标题一起入索引：章节名本身往往就是最好的检索线索
        self._tokens = [tokenize(f"{c.section} {c.section} {c.text}") for c in chunks]
        self._bm25 = BM25(self._tokens, k1=k1, b=b)

    # ---------------------------------------------------------------- 构建
    @classmethod
    def build(
        cls,
        docs_dir: str | Path,
        max_chars: int = DEFAULT_MAX_CHARS,
        overlap: int = DEFAULT_OVERLAP,
    ) -> tuple["DocIndex", BuildReport]:
        root = Path(docs_dir)
        report = BuildReport()
        if not root.exists():
            raise IndexLoadError(f"文档目录不存在：{root}")
        if not root.is_dir():
            raise IndexLoadError(f"不是目录：{root}")

        docs = []
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                report.files.append(
                    {"path": str(path), "ok": False, "reason": f"跳过不支持的类型 {path.suffix or '(无扩展名)'}"}
                )
                continue
            try:
                doc = load_document(path)
            except LoadError as exc:
                report.files.append({"path": str(path), "ok": False, "reason": str(exc)})
                continue
            # 编号用 d01/d02 而非文件名：中文长文件名会让 chunk_id 不可读，
            # 文件名仍完整保留在 chunk.document 与来源清单里
            doc.doc_id = f"d{len(docs) + 1:02d}"
            docs.append(doc)
            report.files.append(
                {
                    "path": str(path),
                    "ok": True,
                    "doc_id": doc.doc_id,
                    "document": doc.document,
                    "chars": doc.char_count,
                }
            )

        chunks = chunk_documents(docs, max_chars=max_chars, overlap=overlap)
        per_doc = Counter(c.doc_id for c in chunks)
        for item in report.files:
            if item["ok"]:
                item["chunks"] = per_doc.get(item["doc_id"], 0)

        meta = {
            "version": INDEX_VERSION,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source_dir": str(root),
            "chunk_count": len(chunks),
            "doc_count": len(docs),
            "params": {
                "max_chars": max_chars,
                "overlap": overlap,
                "k1": BM25_K1,
                "b": BM25_B,
                "tokenizer": tokenizer_name(),
            },
            "documents": [
                {
                    "doc_id": doc.doc_id,
                    "document": doc.document,
                    "chars": doc.char_count,
                    "chunks": per_doc.get(doc.doc_id, 0),
                }
                for doc in docs
            ],
        }
        report.chunk_count = len(chunks)
        report.doc_count = len(docs)
        return cls(chunks, meta=meta), report

    # ---------------------------------------------------------------- 持久化
    def save(self, index_dir: str | Path) -> Path:
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        (out / "meta.json").write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return out

    @classmethod
    def load(cls, index_dir: str | Path) -> "DocIndex":
        root = Path(index_dir)
        chunks_path = root / "chunks.jsonl"
        meta_path = root / "meta.json"
        if not chunks_path.exists() or not meta_path.exists():
            raise IndexLoadError(
                f"索引不存在：{root}。请先运行 "
                "python -m src.build_index --input data/docs --output data/index"
            )
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise IndexLoadError(f"索引元数据损坏（{meta_path}）：{exc}。请重新建立索引") from exc

        version = meta.get("version")
        if version != INDEX_VERSION:
            raise IndexLoadError(
                f"索引版本不匹配（文件 {version}，程序 {INDEX_VERSION}）。请重新建立索引"
            )

        chunks = []
        with chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    chunks.append(Chunk.from_dict(json.loads(line)))
                except (json.JSONDecodeError, KeyError) as exc:
                    raise IndexLoadError(f"索引片段损坏：{exc}。请重新建立索引") from exc
        if not chunks:
            raise IndexLoadError(f"索引为空：{chunks_path}。请放入文档后重新建立索引")

        params = meta.get("params", {})
        return cls(chunks, meta=meta, k1=params.get("k1", BM25_K1), b=params.get("b", BM25_B))

    # ---------------------------------------------------------------- 检索
    @property
    def vocab(self) -> set[str]:
        return self._bm25.vocab

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def doc_count(self) -> int:
        return len(self._by_doc)

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        """返回得分大于 0 的片段。完全无词命中时返回空列表，不硬凑结果。"""
        query_tokens = tokenize(query)
        if not query_tokens or not self.chunks:
            return []
        scores = self._bm25.scores(query_tokens)
        ranked = sorted(
            ((score, idx) for idx, score in enumerate(scores) if score > 0),
            key=lambda pair: pair[0],
            reverse=True,
        )[: max(1, top_k)]
        return [Hit(chunk=self.chunks[idx], score=score) for score, idx in ranked]

    def matched_terms(self, query: str) -> list[str]:
        """查询中真正出现在索引词表里的词，用于向模型说明命中情况。"""
        vocab = self.vocab
        seen: list[str] = []
        for token in tokenize(query):
            if token in vocab and token not in seen:
                seen.append(token)
        return seen

    def read_context(self, chunk_id: str, window: int = 1) -> list[Chunk]:
        """读取同一文档中该片段前后 window 个邻居，补足被切口截断的上下文。"""
        chunk = self._by_id.get(str(chunk_id).strip())
        if chunk is None:
            raise KeyError(f"片段不存在：{chunk_id}。请使用 search_docs 返回的 chunk_id")
        group = self._by_doc[chunk.doc_id]
        position = next(i for i, item in enumerate(group) if item.chunk_id == chunk.chunk_id)
        window = max(0, min(int(window), 3))
        start = max(0, position - window)
        end = min(len(group), position + window + 1)
        return group[start:end]

    def describe(self) -> str:
        if not self.chunks:
            return "知识库为空（0 个文档）。"
        docs = self.meta.get("documents", [])
        names = "、".join(item["document"] for item in docs[:5])
        more = f" 等 {len(docs)} 个文档" if len(docs) > 5 else ""
        return f"知识库已加载：{len(docs)} 个文档 / {len(self.chunks)} 个片段（{names}{more}）。"


def try_load_index(index_dir: str | Path) -> tuple[DocIndex | None, str]:
    """加载失败不抛异常，返回原因字符串，由调用方决定如何提示。"""
    try:
        return DocIndex.load(index_dir), ""
    except IndexLoadError as exc:
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001 - 任何异常都不应让 Agent 起不来
        return None, f"索引加载失败：{type(exc).__name__}: {exc}"
