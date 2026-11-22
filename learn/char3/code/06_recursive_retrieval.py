# 递归检索

import pandas as pd
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import RecursiveRetriever
from llama_index.core.schema import IndexNode
from llama_index.experimental.query_engine import PandasQueryEngine
from tqdm.auto import tqdm

from model_manager import (
    BGE_MODEL_PATH,
    C3_EXCEL_PATH,
    ENV_PATH,
    build_llamaindex_embeddings,
    build_llm,
)

# 配置模型（Qwen 接口 + 本地 bge）
from dotenv import load_dotenv

load_dotenv(ENV_PATH, override=True)
Settings.llm = build_llm()
Settings.embed_model, device = build_llamaindex_embeddings()
print(f"[Embedding] 模型: {BGE_MODEL_PATH} | device: {device}")

# 1. 加载数据并为每个工作表创建查询引擎和摘要节点
xls = pd.ExcelFile(C3_EXCEL_PATH)
df_query_engines = {}
all_nodes = []

for sheet_name in tqdm(xls.sheet_names, desc="构建各工作表查询引擎", unit="表"):
    df = pd.read_excel(xls, sheet_name=sheet_name)

    query_engine = PandasQueryEngine(df=df, llm=Settings.llm, verbose=True)

    year = sheet_name.replace("年份_", "")
    summary = f"这个表格包含了年份为 {year} 的电影信息，可以用来回答关于这一年电影的具体问题。"
    node = IndexNode(text=summary, index_id=sheet_name)
    all_nodes.append(node)

    df_query_engines[sheet_name] = query_engine

# 2. 创建顶层索引（只包含摘要节点）
with tqdm(total=1, desc="构建摘要向量索引", unit="次") as pbar:
    vector_index = VectorStoreIndex(all_nodes)
    pbar.update(1)

# 3. 创建递归检索器
vector_retriever = vector_index.as_retriever(similarity_top_k=1)
recursive_retriever = RecursiveRetriever(
    "vector",
    retriever_dict={"vector": vector_retriever},
    query_engine_dict=df_query_engines,
    verbose=True,
)

# 4. 创建查询引擎
query_engine = RetrieverQueryEngine.from_args(recursive_retriever)

# 5. 执行查询
query = "1994年评分人数最少的电影是哪一部？"
print(f"查询: {query}")
with tqdm(total=1, desc="递归检索 + LLM 回答", unit="次") as pbar:
    response = query_engine.query(query)
    pbar.update(1)
print(f"回答: {response}")
