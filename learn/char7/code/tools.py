"""Agentic RAG 工具集（本地模型版）。

定义 Agent 可调用的检索工具：
- VectorSearchTool: 本地向量库语义检索（本地 BGE embedding）
- build_web_search_tool: 互联网实时搜索（可选，需 TAVILY_API_KEY）
- build_knowledge_base: 构建 Chroma 知识库（分批写入 + tqdm）

每个工具的 description 对 Agent 的工具选择决策至关重要。
"""

from typing import List, Optional

from tqdm.auto import tqdm

from model_manager import (
    CHROMA_DIR,
    Chroma,
    RecursiveCharacterTextSplitter,
    build_langchain_embeddings,
    require,
)

# ============================================================
# 工具1：向量数据库检索
# ============================================================
class VectorSearchTool:
    """把向量库检索封装成 Agent 可调用的工具。

    注意：LangChain 的 @tool 装饰器只适合模块级函数。直接装饰实例方法会把
    self 当成第一个参数（query），运行时报参数错。这里在 __init__ 中通过闭包
    创建工具，既保留了实例状态，又保证了参数签名正确。
    """

    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.search = self._build_tool()

    def _build_tool(self):
        vectorstore = self.vectorstore

        from langchain_core.tools import tool

        @tool("vector_search")
        def search(query: str, k: int = 5) -> str:
            """在本地向量知识库中检索与查询语义相关的文档。

            适用场景：
            - 查询需要从知识库中获取特定事实或概念
            - 问题涉及已有文档中的内容
            - 需要精确的文本片段作为答案依据

            不适用场景：
            - 需要最新实时信息（请使用 web_search 工具）
            - 需要结构化关系查询（请使用 kg_query 工具）

            Args:
                query: 经过优化的查询文本（建议包含关键词）
                k: 返回文档数量，默认5

            Returns:
                格式化的检索结果，包含文档内容和相关性分数
            """
            docs = vectorstore.similarity_search_with_score(query, k=k)
            if not docs:
                return (
                    "[vector_search 结果] 未找到相关文档。建议尝试："
                    "1) 使用同义词改写查询 2) 减少限定条件 3) 改用 web_search 工具"
                )

            results = []
            for i, (doc, score) in enumerate(docs, 1):
                results.append(
                    f"[文档{i}] 相关性: {score:.4f} | "
                    f"内容: {doc.page_content[:500]}"
                    + ("..." if len(doc.page_content) > 500 else "")
                    + f" | 来源: {doc.metadata.get('source', '未知')}"
                )
            return "\n\n".join(results)

        return search

# ============================================================
# 工具2：Web 搜索（惰性创建，避免无 key 时 import 就报错）
# ============================================================
def build_web_search_tool():
    """创建 Tavily Web 搜索工具；调用前请确保已设置 TAVILY_API_KEY。"""
    from langchain_community.tools.tavily_search import TavilySearchResults

    return TavilySearchResults(
        max_results=3,
        search_depth="advanced",
        include_answer=True,
        description=(
            "在互联网上搜索实时信息。"
            "适用场景：需要最新新闻、实时数据、近期事件时使用。"
            "不适用于查询本地知识库中已有的内容。"
            "输入应为简洁的搜索关键词或短语。"
        ),
    )

# ============================================================
# 知识库构建
# ============================================================
def build_knowledge_base(
    documents: List[str],
    embedding_model_name: Optional[str] = None,  # 兼容旧签名，实际使用本地模型
    collection_name: str = "agentic_rag_demo",
    persist_directory: Optional[str] = None,
    chunk_size: int = 300,
    chunk_overlap: int = 50,
    batch_size: int = 64,
):
    """构建向量知识库（本地 BGE + Chroma 分批写入）。

    Args:
        documents: 文档文本列表
        embedding_model_name: 已废弃，保留仅为兼容旧调用；实际用本地 bge_small_zh_v1.5
        collection_name: Chroma 集合名称
        persist_directory: 持久化目录，默认 learn/char7/output/index/chroma_agentic_rag
        chunk_size / chunk_overlap: 分块参数
        batch_size: 写入批次大小
    """
    # 用别名接收，避免 "Chroma = require(Chroma, ...)" 把 Chroma 变成局部变量后
    # 右侧引用触发 UnboundLocalError
    chroma_cls = require(Chroma, "Chroma", "请安装 langchain-chroma。")
    splitter_cls = require(
        RecursiveCharacterTextSplitter,
        "RecursiveCharacterTextSplitter",
        "请安装 langchain-text-splitters。",
    )

    from langchain_core.documents import Document

    if embedding_model_name:
        print(f"[提示] 已忽略 embedding_model_name='{embedding_model_name}'，统一使用本地 BGE")

    text_splitter = splitter_cls(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )

    docs = [Document(page_content=text) for text in documents]
    chunks = text_splitter.split_documents(docs)
    print(f"[知识库] {len(documents)} 篇文档 -> {len(chunks)} 个文本块")

    embeddings = build_langchain_embeddings()
    persist_directory = persist_directory or CHROMA_DIR

    vectorstore = chroma_cls(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )

    for start in tqdm(range(0, len(chunks), batch_size), desc="写入向量库", unit="批"):
        vectorstore.add_documents(chunks[start:start + batch_size])

    print(f"知识库构建完成: {len(chunks)} 个文本块, collection={collection_name}")
    print(f"持久化目录: {persist_directory}")
    return vectorstore
