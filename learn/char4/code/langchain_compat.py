"""LangChain 1.x / 0.3.x 兼容导入层 + 缺失依赖降级。

用户环境：langchain 1.2.15 + langchain-classic 1.0.3 + langchain-community 0.4.1
（旧 langchain.chains / retrievers / text_splitter 已迁到 langchain_classic /
langchain_text_splitters；Chroma 迁到 langchain_chroma）。

另外三个包不在 learn/requirements.txt 中，这里做降级，避免脚本直接挂：
- langchain-openai 缺失 → 回退 langchain_community.chat_models.ChatOpenAI
- faiss 缺失        → 回退内置 numpy 向量库（接口与 FAISS 兼容）
- bilibili-api 缺失 → 由调用方使用内置示例数据
"""

import importlib
import os
import pickle
from typing import Any, List, Sequence

import numpy as np
from langchain_core.documents import Document


def _try_import(candidates, what: str):
    """按顺序尝试候选路径，全部失败返回 None（不阻断其他模块导入）。"""
    errors = []
    for module_path, attr in candidates:
        try:
            module = importlib.import_module(module_path)
            return getattr(module, attr)
        except (ImportError, AttributeError, ModuleNotFoundError) as exc:
            errors.append(f"{module_path}.{attr}: {exc}")
    print(f"[兼容层] 未能导入 {what}，已尝试 {len(errors)} 条路径。最后错误: {errors[-1] if errors else 'n/a'}")
    return None


def require(obj, name: str, hint: str = ""):
    """使用前校验，缺失时给出可执行的安装提示。"""
    if obj is None:
        raise ImportError(f"当前环境缺少 {name}。{hint}".strip())
    return obj


# ---------------------------------------------------------------------------
# LangChain 核心类
# ---------------------------------------------------------------------------
AttributeInfo = _try_import(
    [
        ("langchain_classic.chains.query_constructor.base", "AttributeInfo"),
        ("langchain_classic.retrievers.self_query.base", "AttributeInfo"),
        ("langchain.chains.query_constructor.base", "AttributeInfo"),
    ],
    "AttributeInfo",
)

SelfQueryRetriever = _try_import(
    [
        ("langchain_classic.retrievers.self_query.base", "SelfQueryRetriever"),
        ("langchain_classic.retrievers.self_query", "SelfQueryRetriever"),
        ("langchain.retrievers.self_query.base", "SelfQueryRetriever"),
    ],
    "SelfQueryRetriever",
)

ContextualCompressionRetriever = _try_import(
    [
        ("langchain_classic.retrievers", "ContextualCompressionRetriever"),
        ("langchain_classic.retrievers.contextual_compression", "ContextualCompressionRetriever"),
        ("langchain.retrievers", "ContextualCompressionRetriever"),
        ("langchain.retrievers.contextual_compression", "ContextualCompressionRetriever"),
    ],
    "ContextualCompressionRetriever",
)

DocumentCompressorPipeline = _try_import(
    [
        ("langchain_classic.retrievers.document_compressors", "DocumentCompressorPipeline"),
        ("langchain_classic.retrievers.document_compressors.pipeline", "DocumentCompressorPipeline"),
        ("langchain.retrievers.document_compressors", "DocumentCompressorPipeline"),
    ],
    "DocumentCompressorPipeline",
)

LLMChainExtractor = _try_import(
    [
        ("langchain_classic.retrievers.document_compressors", "LLMChainExtractor"),
        ("langchain_classic.retrievers.document_compressors.chain_extract", "LLMChainExtractor"),
        ("langchain.retrievers.document_compressors", "LLMChainExtractor"),
        ("langchain.retrievers.document_compressors.chain_extract", "LLMChainExtractor"),
    ],
    "LLMChainExtractor",
)

BaseDocumentCompressor = _try_import(
    [
        ("langchain_classic.retrievers.document_compressors.base", "BaseDocumentCompressor"),
        ("langchain_classic.retrievers.document_compressors", "BaseDocumentCompressor"),
        ("langchain.retrievers.document_compressors.base", "BaseDocumentCompressor"),
    ],
    "BaseDocumentCompressor",
)

RecursiveCharacterTextSplitter = _try_import(
    [
        ("langchain_text_splitters", "RecursiveCharacterTextSplitter"),
        ("langchain.text_splitter", "RecursiveCharacterTextSplitter"),
    ],
    "RecursiveCharacterTextSplitter",
)

Chroma = _try_import(
    [
        ("langchain_chroma", "Chroma"),
        ("langchain_community.vectorstores", "Chroma"),
    ],
    "Chroma",
)

HumanMessage = _try_import(
    [
        ("langchain_core.messages", "HumanMessage"),
        ("langchain.schema", "HumanMessage"),
    ],
    "HumanMessage",
)

TextLoader = _try_import(
    [
        ("langchain_community.document_loaders", "TextLoader"),
        ("langchain_core.document_loaders", "TextLoader"),
    ],
    "TextLoader",
)

# ---------------------------------------------------------------------------
# ChatOpenAI：learn 环境未装 langchain-openai 时回退到 community
# ---------------------------------------------------------------------------
ChatOpenAI = _try_import(
    [
        ("langchain_openai", "ChatOpenAI"),
        ("langchain_community.chat_models", "ChatOpenAI"),
        ("langchain.chat_models", "ChatOpenAI"),
    ],
    "ChatOpenAI",
)

# ---------------------------------------------------------------------------
# BiliBiliLoader：可选，缺失时调用方用内置示例数据
# ---------------------------------------------------------------------------
BiliBiliLoader = _try_import(
    [
        ("langchain_community.document_loaders", "BiliBiliLoader"),
        ("langchain_community.document_loaders.bilibili", "BiliBiliLoader"),
    ],
    "BiliBiliLoader",
)

# ---------------------------------------------------------------------------
# ChromaTranslator：显式指定翻译器，绕过 SelfQueryRetriever 自动探测
# （自动探测会 import DatabricksVectorSearch，缺 databricks 依赖时直接崩）
# ---------------------------------------------------------------------------
ChromaTranslator = _try_import(
    [
        ("langchain_community.query_constructors.chroma", "ChromaTranslator"),
        ("langchain_classic.query_constructors.chroma", "ChromaTranslator"),
        ("langchain.query_constructors.chroma", "ChromaTranslator"),
    ],
    "ChromaTranslator",
)

if ChromaTranslator is None:
    # 官方 translator 不可用时，用与 Chroma 语法完全一致的最小实现兜底
    try:
        from langchain_classic.chains.query_constructor.ir import (
            Comparator,
            Operator,
            Visitor,
        )
    except ImportError:  # pragma: no cover
        from langchain.chains.query_constructor.ir import (  # type: ignore
            Comparator,
            Operator,
            Visitor,
        )

    class _FallbackChromaTranslator(Visitor):
        """把 StructuredQuery 翻译成 Chroma 的 where 过滤语法。"""

        allowed_comparators = [
            Comparator.EQ, Comparator.NE, Comparator.GT, Comparator.GTE,
            Comparator.LT, Comparator.LTE, Comparator.IN, Comparator.NIN,
        ]
        allowed_operators = [Operator.AND, Operator.OR]

        _OP_MAP = {
            Comparator.EQ: "$eq", Comparator.NE: "$ne",
            Comparator.GT: "$gt", Comparator.GTE: "$gte",
            Comparator.LT: "$lt", Comparator.LTE: "$lte",
            Comparator.IN: "$in", Comparator.NIN: "$nin",
        }

        def visit_operation(self, operation):
            args = [arg.accept(self) for arg in operation.arguments]
            return {"$and" if operation.operator == Operator.AND else "$or": args}

        def visit_comparison(self, comparison):
            return {comparison.attribute: {self._OP_MAP[comparison.comparator]: comparison.value}}

        def visit_structured_query(self, structured_query):
            kwargs = {}
            if structured_query.filter is not None:
                kwargs["filter"] = structured_query.filter.accept(self)
            if getattr(structured_query, "limit", None) is not None:
                kwargs["k"] = structured_query.limit
            return structured_query.query, kwargs

    ChromaTranslator = _FallbackChromaTranslator
    print("[兼容层] 使用内置 ChromaTranslator 兜底（语法与 Chroma where 一致）")

# ---------------------------------------------------------------------------
# FAISS：faiss 缺失时回退内置 numpy 向量库
# ---------------------------------------------------------------------------
try:
    from langchain_community.vectorstores import FAISS as _RealFAISS
    _HAS_FAISS = True
except Exception:  # noqa: BLE001
    _RealFAISS = None
    _HAS_FAISS = False


class _NumpyRetriever:
    def __init__(self, store, k: int):
        self.store = store
        self.k = k

    def get_relevant_documents(self, query: str, **kwargs):
        return self.store.similarity_search(query, k=self.k)

    def invoke(self, query, **kwargs):
        return self.get_relevant_documents(query)

    async def aget_relevant_documents(self, query: str, **kwargs):
        return self.get_relevant_documents(query)


class NumpyVectorStore:
    """faiss 不可用时的最小替代，接口对齐 langchain FAISS 的常用子集。"""

    def __init__(self, documents: List[Document], vectors, embedding=None):
        self.documents = list(documents)
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = vectors
        self._normed = vectors / np.where(norms == 0, 1.0, norms)
        self.embedding = embedding

    @classmethod
    def from_documents(cls, documents, embedding, **kwargs):
        texts = [d.page_content for d in documents]
        vectors = embedding.embed_documents(texts)
        print("[向量库] faiss 不可用，使用内置 numpy 向量库（接口兼容）")
        return cls(documents, vectors, embedding)

    def save_local(self, folder_path: str, **kwargs) -> None:
        os.makedirs(folder_path, exist_ok=True)
        with open(os.path.join(folder_path, "store.pkl"), "wb") as f:
            pickle.dump({"docs": self.documents, "vectors": self.vectors}, f)

    @classmethod
    def load_local(cls, folder_path: str, embedding=None, **kwargs):
        with open(os.path.join(folder_path, "store.pkl"), "rb") as f:
            data = pickle.load(f)
        return cls(data["docs"], data["vectors"], embedding)

    def similarity_search(self, query: str, k: int = 4, **kwargs):
        q = np.asarray(self.embedding.embed_query(query), dtype=np.float32)
        qn = float(np.linalg.norm(q)) or 1.0
        scores = self._normed @ (q / qn)
        idx = np.argsort(-scores)[: int(k)]
        return [self.documents[i] for i in idx]

    def as_retriever(self, search_kwargs=None, **kwargs):
        k = int((search_kwargs or {}).get("k", 4))
        return _NumpyRetriever(self, k)


FAISS = _RealFAISS if _HAS_FAISS else NumpyVectorStore


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def cosine_similarity_matrix(query_vec: Sequence[float], doc_vecs: Sequence[Sequence[float]]) -> np.ndarray:
    """本地余弦相似度，替代 community 1.x 已移除的 cosine_similarity。"""
    q = np.asarray(query_vec, dtype=np.float64)
    d = np.asarray(doc_vecs, dtype=np.float64)
    if d.ndim == 1:
        d = d.reshape(1, -1)
    qn = float(np.linalg.norm(q))
    dn = np.linalg.norm(d, axis=1)
    denom = qn * dn
    denom[denom == 0] = 1e-12
    return (d @ q) / denom


def make_demo_video_docs() -> List[Document]:
    """BiliBiliLoader / 网络不可用时的示例视频数据，字段结构与真实元数据一致。"""
    samples = [
        {"title": "从零理解 RAG 检索增强生成", "author": "示例作者A", "source": "BV1Bo4y1A7FU",
         "view_count": 128000, "length": 920},
        {"title": "向量数据库入门：Milvus 实战", "author": "示例作者B", "source": "BV1ug4y157xA",
         "view_count": 46000, "length": 1580},
        {"title": "LangChain 快速上手", "author": "示例作者C", "source": "BV1yh411V7ge",
         "view_count": 89000, "length": 420},
    ]
    return [
        Document(
            page_content=f"{s['title']} 由 {s['author']} 发布，时长 {s['length']} 秒，播放 {s['view_count']} 次。",
            metadata=dict(s),
        )
        for s in samples
    ]


__all__ = [
    "AttributeInfo",
    "SelfQueryRetriever",
    "ContextualCompressionRetriever",
    "BaseDocumentCompressor",
    "DocumentCompressorPipeline",
    "LLMChainExtractor",
    "RecursiveCharacterTextSplitter",
    "Chroma",
    "FAISS",
    "NumpyVectorStore",
    "ChatOpenAI",
    "BiliBiliLoader",
    "ChromaTranslator",
    "TextLoader",
    "HumanMessage",
    "Document",
    "cosine_similarity_matrix",
    "make_demo_video_docs",
    "require",
]
