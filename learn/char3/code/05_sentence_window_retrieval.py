"""句子窗口检索 vs 常规分块检索（本地模型 / WSL 路径 / 真实进度）。

- 检索：LocalVectorRetriever（numpy 余弦 top-k + 关键词加权）；
- PDF：PyMuPDF 提取，避免 pypdf 对报告类 PDF 抽出乱码；
- LLM：OpenAI 兼容 CustomLLM，绕开 llama_index 对模型名的白名单校验。
"""

from llama_index.core import Document, Settings
from llama_index.core.node_parser import SentenceSplitter, SentenceWindowNodeParser
from tqdm.auto import tqdm

from model_manager import (
    C3_PDF_PATH,
    EMBEDDING_BATCH_SIZE,
    LocalVectorRetriever,
    build_llamaindex_embeddings,
    build_llm,
    embed_nodes_with_progress,
    read_pdf_text,
)

# 1. 配置模型
Settings.llm = build_llm()
Settings.embed_model, device = build_llamaindex_embeddings()

PROMPT_TEMPLATE = """请根据下面提供的上下文信息来回答问题。
请确保你的回答完全基于这些上下文。
如果上下文中没有足够的信息来回答问题，请直接告知："抱歉，我无法根据提供的上下文找到相关信息来回答此问题。"

上下文:
{context}

问题: {question}

回答:"""


def answer(query: str, retriever: LocalVectorRetriever, use_window: bool) -> str:
    """检索 top-k 后拼上下文，调用 LLM 回答。use_window=True 时用句子窗口还原。"""
    hits = retriever.retrieve(query, top_k=5)

    contexts = []
    for node, score in hits:
        if use_window:
            text = (node.metadata or {}).get("window") or node.text or ""
        else:
            text = node.text or ""
        contexts.append(text)
        preview = " ".join(text.split())[:70]
        print(f"  [命中] score={score:.4f} | {preview}...")

    prompt = PROMPT_TEMPLATE.format(context="\n\n".join(contexts), question=query)
    return str(Settings.llm.complete(prompt))


# 2. 用 PyMuPDF 读 PDF，构造 Document
print("--> 正在提取 PDF 文本...")
full_text = read_pdf_text(C3_PDF_PATH)
documents = [Document(text=full_text, metadata={"file_path": C3_PDF_PATH})]
print(f"构造了 {len(documents)} 个文档对象")

# 3. 句子窗口节点
node_parser = SentenceWindowNodeParser.from_defaults(
    window_size=3,
    window_metadata_key="window",
    original_text_metadata_key="original_text",
)
print("--> 正在切分句子窗口节点（CPU 操作）...")
sentence_nodes = node_parser.get_nodes_from_documents(documents)
print(f"句子窗口切分完成，共 {len(sentence_nodes)} 个节点")

sentence_nodes = embed_nodes_with_progress(
    sentence_nodes,
    Settings.embed_model,
    batch_size=EMBEDDING_BATCH_SIZE,
    desc="句子窗口节点向量化",
)
sentence_retriever = LocalVectorRetriever(sentence_nodes, Settings.embed_model, desc="句子窗口")

# 4. 常规分块节点（基准）
base_parser = SentenceSplitter(chunk_size=512)
print("--> 正在切分常规分块节点（CPU 操作）...")
base_nodes = base_parser.get_nodes_from_documents(documents)
print(f"常规分块切分完成，共 {len(base_nodes)} 个节点")

base_nodes = embed_nodes_with_progress(
    base_nodes,
    Settings.embed_model,
    batch_size=EMBEDDING_BATCH_SIZE,
    desc="常规分块节点向量化",
)
base_retriever = LocalVectorRetriever(base_nodes, Settings.embed_model, desc="常规分块")

# 5. 执行查询并对比
# 说明：原课程示例问题 "What are the concerns surrounding the AMOC?" 在这份
# IPCC WGII 第 3 章里只出现在缩略语表（AMOC 仅为缩写定义），没有实质讨论，
# 因此 LLM 会如实回答"无法根据上下文作答"，这正是 RAG 防幻觉的正常表现。
# 下面用两个问题对照：一个文档内无答案，一个文档内确有内容。
QUERIES = [
    "What are the concerns surrounding the AMOC?",
    "What are the impacts of coral bleaching on reef ecosystems?",
]

for query in QUERIES:
    print("=" * 70)
    print(f"查询: {query}")
    print()

    with tqdm(total=2, desc="两种检索 + LLM 回答", unit="次") as pbar:
        print("--- 句子窗口检索结果 ---")
        window_answer = answer(query, sentence_retriever, use_window=True)
        print(f"回答: {window_answer}")
        print()
        pbar.update(1)

        print("--- 常规分块检索结果 ---")
        base_answer = answer(query, base_retriever, use_window=False)
        print(f"回答: {base_answer}")
        print()
        pbar.update(1)
