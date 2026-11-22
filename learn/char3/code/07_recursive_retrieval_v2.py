# 两步式递归检索（摘要路由 + 内容过滤）

import pandas as pd
from dotenv import load_dotenv
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from tqdm.auto import tqdm

from model_manager import (
    BGE_MODEL_PATH,
    C3_EXCEL_PATH,
    ENV_PATH,
    build_llamaindex_embeddings,
    build_llm,
)

# 配置模型（Qwen 接口 + 本地 bge）
load_dotenv(ENV_PATH, override=True)
Settings.llm = build_llm()
Settings.embed_model, device = build_llamaindex_embeddings()
print(f"[Embedding] 模型: {BGE_MODEL_PATH} | device: {device}")

# 1. 加载和预处理数据
xls = pd.ExcelFile(C3_EXCEL_PATH)
summary_docs = []
content_docs = []

for sheet_name in tqdm(xls.sheet_names, desc="加载并处理工作表", unit="表"):
    df = pd.read_excel(xls, sheet_name=sheet_name)

    if "评分人数" in df.columns:
        df["评分人数"] = df["评分人数"].astype(str).str.replace("人评价", "").str.strip()
        df["评分人数"] = pd.to_numeric(df["评分人数"], errors="coerce").fillna(0).astype(int)

    year = sheet_name.replace("年份_", "")
    summary_docs.append(
        Document(
            text=f"这个表格包含了年份为 {year} 的电影信息，包括电影名称、导演、评分、评分人数等。",
            metadata={"sheet_name": sheet_name},
        )
    )
    content_docs.append(
        Document(text=df.to_string(index=False), metadata={"sheet_name": sheet_name})
    )

print("数据加载和处理完成。\n")

# 2. 构建向量索引（默认内存 SimpleVectorStore，支持元数据过滤）
with tqdm(total=2, desc="构建摘要/内容索引", unit="个") as pbar:
    summary_index = VectorStoreIndex(summary_docs)
    pbar.update(1)
    content_index = VectorStoreIndex(content_docs)
    pbar.update(1)
print("摘要索引和内容索引构建完成。\n")


# 3. 定义两步式查询逻辑
def query_safe_recursive(query_str):
    print("--- 开始执行查询 ---")
    print(f"查询: {query_str}")

    print("\n第一步：在摘要索引中进行路由...")
    summary_retriever = VectorIndexRetriever(index=summary_index, similarity_top_k=1)
    retrieved_nodes = summary_retriever.retrieve(query_str)

    if not retrieved_nodes:
        return "抱歉，未能找到相关的电影年份信息。"

    matched_sheet_name = retrieved_nodes[0].node.metadata["sheet_name"]
    print(f"路由结果：匹配到工作表 -> {matched_sheet_name}")

    print("\n第二步：在内容索引中检索具体信息...")
    content_retriever = VectorIndexRetriever(
        index=content_index,
        similarity_top_k=1,
        filters=MetadataFilters(
            filters=[ExactMatchFilter(key="sheet_name", value=matched_sheet_name)]
        ),
    )
    query_engine = RetrieverQueryEngine.from_args(content_retriever)
    response = query_engine.query(query_str)

    print("--- 查询执行结束 ---\n")
    return response


# 4. 执行查询
query = "1994年评分人数最少的电影是哪一部？"
with tqdm(total=1, desc="两步式检索 + LLM 回答", unit="次") as pbar:
    response = query_safe_recursive(query)
    pbar.update(1)
print(f"最终回答: {response}")
