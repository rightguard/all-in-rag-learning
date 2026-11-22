from tqdm.auto import tqdm
from llama_index.core import VectorStoreIndex, Document, Settings

from model_manager import BGE_MODEL_PATH, LLAMAINDEX_PERSIST_PATH, build_llamaindex_embeddings

# 1. 配置全局嵌入模型（本地路径）
Settings.embed_model, device = build_llamaindex_embeddings()
print(f"[Embedding] 模型: {BGE_MODEL_PATH} | device: {device}")

# 2. 创建示例文档
texts = [
    "张三是法外狂徒",
    "LlamaIndex是一个用于构建和查询私有或领域特定数据的框架。",
    "它提供了数据连接、索引和查询接口等工具。",
]
docs = [Document(text=t) for t in texts]

# 3. 创建索引并持久化到本地（WSL 路径）
with tqdm(total=1, desc="构建 LlamaIndex 索引", unit="次") as pbar:
    index = VectorStoreIndex.from_documents(docs)
    pbar.update(1)

index.storage_context.persist(persist_dir=LLAMAINDEX_PERSIST_PATH)
print(f"LlamaIndex 索引已保存至: {LLAMAINDEX_PERSIST_PATH}")
