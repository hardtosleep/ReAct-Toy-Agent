"""pytest 公共配置与共享夹具。"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag.retriever import DocIndex  # noqa: E402

DOC_A = """# 项目说明

## 提交要求

项目需要提交公开 GitHub 仓库链接，并在 README 中写清组员名单与分工、系统设计说明、环境依赖与运行命令。

仓库中不得包含大文件与日志产物，各组员须使用本人账号提交。

## 终止条件

步数达到 max_steps 时终止循环，连续三次解析失败也会终止。
"""

DOC_B = """# 接口说明

## 文件格式

系统支持 .md、.docx、.pdf 三种格式导入，不支持旧版 .doc。

扫描版 PDF 无法提取文字，导入时会给出提示。

## 索引更新

第一版不支持增量更新，源文件改动后必须整体重建索引。
"""


@pytest.fixture()
def docs_dir(tmp_path) -> Path:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a-项目说明.md").write_text(DOC_A, encoding="utf-8")
    (root / "b-接口说明.md").write_text(DOC_B, encoding="utf-8")
    return root


@pytest.fixture()
def doc_index(docs_dir) -> DocIndex:
    index, report = DocIndex.build(docs_dir, max_chars=200, overlap=20)
    assert report.ok, report.files
    return index


@pytest.fixture()
def index_dir(tmp_path, doc_index) -> Path:
    out = tmp_path / "index"
    doc_index.save(out)
    return out
