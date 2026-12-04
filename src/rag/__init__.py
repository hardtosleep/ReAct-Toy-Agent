"""本地文档检索（RAG）模块。

职责边界：本包只负责「把文档变成可检索的片段」和「按查询返回片段」，
不感知 Agent 循环，也不调用大模型。来源编号由 citation.py 统一发放，
保证答案里的 [S1] 一定能追溯到具体片段。
"""
from .citation import CitationRegistry
from .chunking import Chunk, chunk_document
from .loaders import LoadError, LoadedDoc, load_document
from .retriever import DocIndex, Hit, tokenize, try_load_index

__all__ = [
    "CitationRegistry",
    "Chunk",
    "chunk_document",
    "DocIndex",
    "Hit",
    "LoadError",
    "LoadedDoc",
    "load_document",
    "tokenize",
    "try_load_index",
]
