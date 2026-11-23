"""重排与精炼（优化分块版）：中文友好分隔符 + 更小 chunk/overlap。

改造要点与 07_rerank_and_refine.py 一致；FAISS 索引使用独立路径避免覆盖。
"""

from typing import Sequence

import torch
import torch.nn.functional as F
from langchain_core.documents import Document
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from langchain_compat import (
    BaseDocumentCompressor,
    ContextualCompressionRetriever,
    DocumentCompressorPipeline,
    FAISS,
    LLMChainExtractor,
    RecursiveCharacterTextSplitter,
    TextLoader,
    require,
)

BaseDocumentCompressor = require(BaseDocumentCompressor, "BaseDocumentCompressor", "请安装 langchain-classic。")
ContextualCompressionRetriever = require(ContextualCompressionRetriever, "ContextualCompressionRetriever", "请安装 langchain-classic。")
DocumentCompressorPipeline = require(DocumentCompressorPipeline, "DocumentCompressorPipeline", "请安装 langchain-classic。")
LLMChainExtractor = require(LLMChainExtractor, "LLMChainExtractor", "请安装 langchain-classic。")
RecursiveCharacterTextSplitter = require(RecursiveCharacterTextSplitter, "RecursiveCharacterTextSplitter", "请安装 langchain-text-splitters。")
TextLoader = require(TextLoader, "TextLoader", "请安装 langchain-community。")

from model_manager import (
    BGE_MODEL_PATH,
    FAISS_INDEX_PATH,
    build_langchain_embeddings,
    build_langchain_llm,
    ensure_ai_corpus,
    print_device_info,
    resolve_device,
)


class ColBERTReranker(BaseDocumentCompressor):
    """本地 BGE 驱动的 ColBERT 风格重排器（MaxSim）。"""

    def __init__(self, device: str = None, **kwargs):
        super().__init__(**kwargs)
        # BaseDocumentCompressor 是 pydantic 模型，未声明字段必须用 object.__setattr__ 写入
        object.__setattr__(self, "device", device or resolve_device())
        print(f"ColBERT 重排器加载本地模型: {BGE_MODEL_PATH}")
        object.__setattr__(self, "tokenizer", AutoTokenizer.from_pretrained(BGE_MODEL_PATH))
        model = AutoModel.from_pretrained(BGE_MODEL_PATH).to(self.device)
        model.eval()
        object.__setattr__(self, "model", model)
        print("ColBERT 重排器加载完成")

    def _encode(self, texts):
        inputs = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=128
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        return F.normalize(outputs.last_hidden_state, p=2, dim=-1), inputs["attention_mask"]

    def calculate_colbert_similarity(self, query_emb, doc_embs, query_mask, doc_masks):
        scores = []
        for i, doc_emb in enumerate(doc_embs):
            doc_mask = doc_masks[i:i + 1]
            similarity = torch.matmul(query_emb, doc_emb.unsqueeze(0).transpose(-2, -1))
            similarity = similarity.masked_fill(~doc_mask.unsqueeze(1).bool(), -1e9)
            max_sim = similarity.max(dim=-1)[0]
            max_sim = max_sim.masked_fill(~query_mask.unsqueeze(0).bool(), 0)
            scores.append(max_sim.sum(dim=-1).item())
        return scores

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks=None,
    ) -> Sequence[Document]:
        if len(documents) == 0:
            return documents

        query_embeddings, query_mask = self._encode([query])
        doc_embeddings, doc_masks = self._encode([doc.page_content for doc in documents])
        scores = self.calculate_colbert_similarity(query_embeddings, doc_embeddings, query_mask, doc_masks)

        scored = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in scored[:5]]


# 初始化配置
device = resolve_device()
print_device_info(device)
hf_bge_embeddings = build_langchain_embeddings()
llm = build_langchain_llm(temperature=0.1)

# 1. 加载和处理文档
corpus_path = ensure_ai_corpus()
print(f"--> 加载语料: {corpus_path}")
documents = TextLoader(corpus_path, encoding="utf-8").load()

# 优化分块策略：减少重叠，使用中文友好的分隔符
text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    chunk_size=300,
    chunk_overlap=20,
)
docs = text_splitter.split_documents(documents)
print(f"切分完成，共 {len(docs)} 个分块")

# 2. 创建向量存储和基础检索器
with tqdm(total=1, desc="构建 FAISS 索引", unit="步") as pbar:
    vectorstore = FAISS.from_documents(docs, hf_bge_embeddings)
    pbar.update(1)
index_path = f"{FAISS_INDEX_PATH}_rerank_v2"
vectorstore.save_local(index_path)
print(f"FAISS 索引已保存到: {index_path}")
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 20})

# 3~6. 重排器 + LLM 压缩器 + 压缩管道
reranker = ColBERTReranker(device=device)
compressor = LLMChainExtractor.from_llm(llm)
pipeline_compressor = DocumentCompressorPipeline(transformers=[reranker, compressor])
final_retriever = ContextualCompressionRetriever(
    base_compressor=pipeline_compressor,
    base_retriever=base_retriever,
)

# 7. 执行查询并展示结果
query = "AI还有哪些缺陷需要克服？"
print(f"\n{'=' * 20} 开始执行查询 {'=' * 20}")
print(f"查询: {query}\n")

print("--- (1) 基础检索结果 (Top 20) ---")
base_results = base_retriever.invoke(query)
for i, doc in enumerate(base_results, 1):
    print(f"  [{i}] {doc.page_content[:100]}...\n")

print("\n--- (2) 管道压缩后结果（ColBERT 重排 + LLM 压缩）---")
with tqdm(total=1, desc="重排与压缩", unit="次") as pbar:
    final_results = final_retriever.invoke(query)
    pbar.update(1)
for i, doc in enumerate(final_results, 1):
    print(f"  [{i}] {doc.page_content}\n")
