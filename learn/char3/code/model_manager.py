"""char3 代码统一改造的基础模块：路径、配置、模型管理、进度显示。

约定（与 learn/char2 已改造代码保持一致）：
- 所有路径使用 WSL Linux 格式，/mnt/e 对应 Windows E 盘；
- 模型只使用本地目录：bge_small_zh_v1.5（文本）、siglip2_base（图像）；
- 所有耗时循环统一通过 tqdm 显示进度；
- 不在此模块 import 时加载模型，避免无意义的显存占用。
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections import Counter
from typing import Any, List, Optional, Sequence

import numpy as np
import torch
import yaml
from dotenv import load_dotenv
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# 1. 路径配置（WSL Linux 格式）
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/mnt/e/all-in-rag"
ENV_PATH = f"{PROJECT_ROOT}/learn/.env"
CONFIG_PATH = f"{PROJECT_ROOT}/learn/config.yaml"

DATA_DIR = f"{PROJECT_ROOT}/data"
CODE_DIR = f"{PROJECT_ROOT}/code"
LEARN_DIR = f"{PROJECT_ROOT}/learn"

BGE_MODEL_PATH = f"{PROJECT_ROOT}/model/bge_small_zh_v1.5"
SIGLIP2_MODEL_PATH = f"{PROJECT_ROOT}/model/siglip2_base"

DRAGON_IMAGE_DIR = f"{DATA_DIR}/C3/dragon"
DRAGON_METADATA_PATH = f"{DATA_DIR}/C4/metadata/dragon.json"
C3_IMAGE_DIR = f"{DATA_DIR}/C3/imgs"
C3_PDF_PATH = f"{DATA_DIR}/C3/pdf/IPCC_AR6_WGII_Chapter03.pdf"
C3_EXCEL_PATH = f"{DATA_DIR}/C3/excel/movie.xlsx"

# ---- 所有输出统一放到 learn/char3 下，按类型分子目录 ----
CHAPTER3_DIR = f"{LEARN_DIR}/char3"
OUTPUT_ROOT = f"{CHAPTER3_DIR}/output"
INDEX_DIR = f"{OUTPUT_ROOT}/index"
FAISS_INDEX_PATH = f"{INDEX_DIR}/faiss_index_store"
LLAMAINDEX_PERSIST_PATH = f"{INDEX_DIR}/llamaindex_index_store"
IMAGE_OUTPUT_DIR = f"{OUTPUT_ROOT}/image"
REPORT_OUTPUT_DIR = f"{OUTPUT_ROOT}/report"

# 保留旧名兼容，指向新的图片输出目录
OUTPUT_DIR = IMAGE_OUTPUT_DIR

# import 时即建好目录，脚本里直接写文件即可
for _d in (OUTPUT_ROOT, INDEX_DIR, FAISS_INDEX_PATH, LLAMAINDEX_PERSIST_PATH,
           IMAGE_OUTPUT_DIR, REPORT_OUTPUT_DIR):
    os.makedirs(_d, exist_ok=True)

# Milvus 连接地址：可由环境变量覆盖，默认本地 Docker 映射端口
MILVUS_URI = os.getenv("MILVUS_URI", "http://localhost:19530")


def ensure_dragon_metadata(
    metadata_path: str = DRAGON_METADATA_PATH,
    image_dir: str = DRAGON_IMAGE_DIR,
) -> str:
    """确保龙类图像元数据存在；缺失时按图片目录生成占位版本。

    仓库里只有图片、没有 dragon.json，直接跑两个 work_* 脚本会 FileNotFoundError。
    这里生成一份结构完整的占位元数据（描述可用占位文本，之后按需手填真实内容），
    让检索流程可以先跑通。
    """
    if os.path.isfile(metadata_path):
        return metadata_path

    images = sorted(
        p for p in glob.glob(os.path.join(image_dir, "*.png"))
        if not os.path.basename(p).lower().startswith("query")
    )
    if not images:
        raise FileNotFoundError(
            f"未找到图像目录 {image_dir} 下的 .png 图片，无法生成元数据。"
        )

    os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
    records = []
    for path in images:
        stem = os.path.splitext(os.path.basename(path))[0]
        category = "dragon" if stem.lower().startswith("dragon") else "other"
        records.append({
            "img_id": stem,
            "path": os.path.basename(path),
            "title": f"{'龙类' if category == 'dragon' else '其他'}图像 {stem}",
            "description": f"占位描述：{stem}。可在 {metadata_path} 中补充真实描述。",
            "category": category,
            "location": "unknown",
            "environment": "unknown",
            "combat_details": {"combat_style": [], "abilities_used": []},
            "scene_info": {"time_of_day": "unknown"},
        })

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"[数据] 未找到 {metadata_path}，已按 {len(records)} 张图片生成占位元数据")
    return metadata_path

# ---------------------------------------------------------------------------
# 2. 配置加载
# ---------------------------------------------------------------------------
load_dotenv(ENV_PATH, override=True)

with open(CONFIG_PATH, "r", encoding="utf-8") as _f:
    CONFIG = yaml.safe_load(_f) or {}

EMBEDDING_CONFIG = CONFIG.get("embedding", {})
REQUESTED_DEVICE = str(EMBEDDING_CONFIG.get("device", "auto")).strip().lower()
EMBEDDING_BATCH_SIZE = int(EMBEDDING_CONFIG.get("batch_size", 32))
NORMALIZE_EMBEDDINGS = bool(EMBEDDING_CONFIG.get("normalize_embeddings", True))
MODEL_CONFIG = CONFIG.get("model", {})


def resolve_device(requested: str = REQUESTED_DEVICE) -> str:
    """优先 CUDA，不可用时自动回退 CPU（与 char2 行为一致）。"""
    cuda_available = torch.cuda.is_available()
    if requested.startswith("cuda"):
        if cuda_available:
            return requested if ":" in requested else "cuda:0"
        print("[警告] 配置指定 CUDA，但 torch.cuda.is_available() 为 False，已自动回退到 CPU。")
        return "cpu"
    if requested == "auto":
        return "cuda:0" if cuda_available else "cpu"
    return "cpu"


def print_device_info(device: str) -> None:
    if device.startswith("cuda"):
        gpu_index = int(device.split(":")[1]) if ":" in device else 0
        total_vram_gb = torch.cuda.get_device_properties(gpu_index).total_memory / 1024 ** 3
        print(f"[GPU] 使用设备: {device} | 显卡: {torch.cuda.get_device_name(gpu_index)} "
              f"| 显存: {total_vram_gb:.1f} GiB | 可见 GPU 数: {torch.cuda.device_count()}")
    else:
        print("[GPU] 使用设备: cpu（未检测到可用 CUDA）")


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """按行做 L2 归一化，零向量保持不变。"""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


# ---------------------------------------------------------------------------
# 3. 本地多模态编码器：siglip2_base（图像） + bge_small_zh_v1.5（文本）
#    用于替换原课程代码中的 Visualized_BGE（需要额外 .pth 权重）。
# ---------------------------------------------------------------------------
class LocalMultimodalEncoder:
    """把图像与文本映射到同一个定长向量空间。

    - 图像特征：siglip2_base 的 vision tower
    - 文本特征：bge_small_zh_v1.5
    - 融合方式：两路分别 L2 归一化后拼接，再做整体 L2 归一化
    - 仅有图像 / 仅有文本时，缺失的一路补零，因此三种查询向量维度一致
    """

    def __init__(
        self,
        device: Optional[str] = None,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        normalize: bool = NORMALIZE_EMBEDDINGS,
    ) -> None:
        from sentence_transformers import SentenceTransformer
        from transformers import AutoProcessor
        try:
            from transformers import SiglipModel
        except ImportError:  # 兼容旧版 transformers
            from transformers import AutoModel as SiglipModel

        self.device = device or resolve_device()
        self.batch_size = int(batch_size)
        self.normalize = bool(normalize)

        print(f"[模型] 加载图像编码器: {SIGLIP2_MODEL_PATH}")
        self.processor = AutoProcessor.from_pretrained(SIGLIP2_MODEL_PATH, local_files_only=True)
        self.vision_model = SiglipModel.from_pretrained(
            SIGLIP2_MODEL_PATH, local_files_only=True
        ).to(self.device).eval()

        print(f"[模型] 加载文本编码器: {BGE_MODEL_PATH}")
        self.text_model = SentenceTransformer(BGE_MODEL_PATH, device=self.device)

        # 探测维度，供 Milvus FieldSchema 使用
        self.image_dim = int(self.vision_model.config.vision_config.hidden_size)
        # 新版本 sentence-transformers 把该方法改名为 get_embedding_dimension
        dim_fn = getattr(
            self.text_model,
            "get_embedding_dimension",
            self.text_model.get_sentence_embedding_dimension,
        )
        self.text_dim = int(dim_fn())
        self.dim = self.image_dim + self.text_dim
        print(f"[模型] 图像维度={self.image_dim} 文本维度={self.text_dim} 融合维度={self.dim}")

    # ---- 单条 / 批量图像编码 ----
    def encode_image_batch(self, image_paths: Sequence[str], desc: str = "图像编码") -> np.ndarray:
        from PIL import Image

        features = []
        for start in tqdm(
            range(0, len(image_paths), self.batch_size),
            desc=desc,
            unit="批",
        ):
            batch = image_paths[start:start + self.batch_size]
            images = [Image.open(p).convert("RGB") for p in batch]
            inputs = self.processor(images=images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                feats = self.vision_model.get_image_features(
                    pixel_values=inputs["pixel_values"]
                )
            features.append(feats.float().cpu().numpy())
        return l2_normalize(np.vstack(features)) if features else np.zeros((0, self.image_dim), dtype=np.float32)

    # ---- 单条 / 批量文本编码 ----
    def encode_text_batch(self, texts: Sequence[str], desc: str = "文本编码") -> np.ndarray:
        vectors = []
        for start in tqdm(
            range(0, len(texts), self.batch_size),
            desc=desc,
            unit="批",
        ):
            batch = texts[start:start + self.batch_size]
            vectors.append(
                self.text_model.encode(
                    list(batch),
                    batch_size=self.batch_size,
                    normalize_embeddings=self.normalize,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
            )
        return l2_normalize(np.vstack(vectors)) if vectors else np.zeros((0, self.text_dim), dtype=np.float32)

    # ---- 兼容原 Visualized_BGE 的 encode(image=..., text=...) 接口 ----
    def encode(
        self,
        image: Optional[str] = None,
        text: Optional[str] = None,
        images: Optional[Sequence[str]] = None,
        texts: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        """返回 shape=(N, dim) 的融合向量，支持 .tolist()[0] 取单条。"""
        if images is None:
            images = [image] if image else []
        if texts is None:
            texts = [text] if text else []
        n = max(len(images), len(texts))
        if n == 0:
            raise ValueError("必须提供图像路径或文本内容")

        if images:
            img_vec = self.encode_image_batch(images, desc="图像编码")
            if len(images) < n:  # 只有部分样本带图
                img_vec = np.vstack([img_vec, np.zeros((n - len(images), self.image_dim), dtype=np.float32)])
        else:
            img_vec = np.zeros((n, self.image_dim), dtype=np.float32)

        if texts:
            txt_vec = self.encode_text_batch(texts, desc="文本编码")
            if len(texts) < n:
                txt_vec = np.vstack([txt_vec, np.zeros((n - len(texts), self.text_dim), dtype=np.float32)])
        else:
            txt_vec = np.zeros((n, self.text_dim), dtype=np.float32)

        return l2_normalize(np.concatenate([img_vec, txt_vec], axis=-1))

    def encode_one(
        self,
        image_path: Optional[str] = None,
        text: Optional[str] = None,
        image: Optional[str] = None,
    ) -> List[float]:
        """编码单条；image 与 image_path 两个关键字都支持。"""
        if image is not None:
            image_path = image
        return self.encode(image=image_path, text=text).tolist()[0]


# ---------------------------------------------------------------------------
# 4b. LlamaIndex 包装：大 batch + 真实进度 + 节点预览缓存
# ---------------------------------------------------------------------------
def build_llamaindex_embeddings(batch_size: int = None):
    """返回 LlamaIndex 用的本地 BGE embedding。

    不使用 llama_index.embeddings.huggingface.HuggingFaceEmbedding：
    各版本对 encode_kwargs/model_kwargs 的透传行为不一致，新版
    sentence-transformers 会报 unexpected keyword argument。
    这里直接实现 BaseEmbedding，只调用 SentenceTransformer 稳定支持的接口。
    """
    from typing import Any

    from llama_index.core.embeddings import BaseEmbedding
    from pydantic import PrivateAttr
    from sentence_transformers import SentenceTransformer

    bs = int(batch_size or EMBEDDING_BATCH_SIZE)
    device = resolve_device()
    model_path = BGE_MODEL_PATH
    do_normalize = bool(NORMALIZE_EMBEDDINGS)

    class LocalBgeEmbedding(BaseEmbedding):
        _model: Any = PrivateAttr(default=None)
        _bs: int = PrivateAttr(default=32)
        _normalize: bool = PrivateAttr(default=True)

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._bs = bs
            self._normalize = do_normalize
            self._model = SentenceTransformer(model_path, device=device)

        def _encode(self, texts) -> List[List[float]]:
            vectors = self._model.encode(
                list(texts),
                batch_size=self._bs,
                normalize_embeddings=self._normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return [v.tolist() for v in vectors]

        def _get_text_embedding(self, text: str) -> List[float]:
            return self._encode([text])[0]

        async def _aget_text_embedding(self, text: str) -> List[float]:
            return self._get_text_embedding(text)

        def _get_query_embedding(self, query: str) -> List[float]:
            return self._get_text_embedding(query)

        async def _aget_query_embedding(self, query: str) -> List[float]:
            return self._get_query_embedding(query)

        def get_text_embedding_batch(
            self, texts, show_progress: bool = False, **kwargs
        ) -> List[List[float]]:
            # 进度由外层 embed_nodes_with_progress 统一负责，这里不再重复
            return self._encode(texts)

    print(f"[Embedding] 模型: {BGE_MODEL_PATH} | device: {device} | batch_size: {bs}")
    return LocalBgeEmbedding(), device


def build_llm(temperature: float = None, max_tokens: int = None):
    """返回一个 OpenAI 兼容接口的 LlamaIndex LLM。

    不使用 llama_index.llms.openai.OpenAI：它会对模型名做官方白名单校验
    （qwen3.7-flash 会直接抛 Unknown model）。这里用 CustomLLM + openai SDK，
    模型名原样透传，适配任何 OpenAI 兼容服务。
    """
    import openai
    from llama_index.core.llms import (
        CompletionResponse,
        CustomLLM,
        LLMMetadata,
    )
    from llama_index.core.llms.callbacks import llm_completion_callback
    from pydantic import PrivateAttr

    model_name = MODEL_CONFIG.get("name", "qwen3.7-flash")
    api_key = os.getenv("QWEN_API_KEY")
    api_base = os.getenv("QWEN_API_BASE_URL")
    temp = float(temperature if temperature is not None else MODEL_CONFIG.get("temperature", 0.5))
    top_p = float(MODEL_CONFIG.get("top_p", 0.9))
    max_tok = int(max_tokens or MODEL_CONFIG.get("max_tokens", 10240))

    class OpenAICompatLLM(CustomLLM):
        _client: Any = PrivateAttr()

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._client = openai.OpenAI(api_key=api_key, base_url=api_base)

        @property
        def metadata(self) -> LLMMetadata:
            return LLMMetadata(
                context_window=32768,
                num_output=max_tok,
                model_name=model_name,
                is_chat_model=True,
            )

        @llm_completion_callback()
        def complete(self, prompt: str, formatted: bool = False, **kwargs) -> CompletionResponse:
            resp = self._client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temp,
                top_p=top_p,
                max_tokens=max_tok,
            )
            return CompletionResponse(text=resp.choices[0].message.content or "")

        @llm_completion_callback()
        def stream_complete(self, prompt: str, formatted: bool = False, **kwargs):
            response = self.complete(prompt, formatted=formatted, **kwargs)

            def _gen():
                yield response

            return _gen()

    print(f"[LLM] 模型: {model_name} | api_base: {api_base} | temperature: {temp}")
    return OpenAICompatLLM()


def read_pdf_text(pdf_path: str = C3_PDF_PATH, desc: str = "提取 PDF 文本") -> str:
    """用 PyMuPDF 提取 PDF 文本。

    SimpleDirectoryReader 默认用 pypdf，对这类报告 PDF 会抽出乱码；
    PyMuPDF 对文本层支持更稳（learn/requirements.txt 已包含 pymupdf）。
    """
    try:
        import pymupdf as fitz
    except ImportError:  # 旧版本只有 fitz
        import fitz

    doc = fitz.open(pdf_path)
    pages = []
    with tqdm(total=doc.page_count, desc=desc, unit="页") as pbar:
        for page in doc:
            pages.append(page.get_text("text"))
            pbar.update(1)
    doc.close()

    text = "\n".join(pages)
    print(f"[PDF] {pdf_path} 共 {len(pages)} 页，提取 {len(text)} 字符")
    return text


def embed_nodes_with_progress(nodes, embed_model, batch_size: int = None, desc: str = "节点向量化"):
    """手动分批给节点算 embedding 并真实更新进度条。

    LlamaIndex 的 VectorStoreIndex(nodes) 会自动调用 embed_model 的批量接口，
    但它的进度条常常不显示/显示 0%。这里显式分批、显式更新 tqdm，
    并把结果写回 node.embedding，让后续建索引直接复用，不会重复计算。
    """
    bs = int(batch_size or EMBEDDING_BATCH_SIZE)
    # 只用节点正文做向量；不同版本 LlamaIndex 的 metadata_mode 行为不一致，
    # 显式取 text 更稳，句子窗口的上下文仍由 MetadataReplacementPostProcessor 还原
    texts = [getattr(node, "text", None) or node.get_content() for node in nodes]
    with tqdm(total=len(texts), desc=desc, unit="条") as pbar:
        for start in range(0, len(texts), bs):
            batch = texts[start:start + bs]
            vectors = embed_model.get_text_embedding_batch(batch, show_progress=False)
            for node, vec in zip(nodes[start:start + bs], vectors):
                node.embedding = vec
            pbar.update(len(batch))
    return nodes


class LocalVectorRetriever:
    """极简内存向量检索器（余弦相似度 top-k）。

    不依赖 LlamaIndex 的 VectorStoreIndex / SimpleVectorStore：
    - 该版本 SimpleVectorStore 的 stores_text 为 False，from_vector_store 直接抛
      "Cannot initialize from a vector store that does not store text."；
    - 且 VectorStoreIndex(nodes) 会对节点再走一遍入库/向量化流程，3 万节点会隐形卡住。
    这里直接对已算好的 embedding 做矩阵乘法，检索结果与余弦 top-k 定义一致。
    """

    def __init__(self, nodes, embed_model, desc: str = "索引", keyword_boost: float = 1.0):
        self.nodes = list(nodes)
        self.embed_model = embed_model
        self.keyword_boost = float(keyword_boost)
        if not self.nodes:
            raise ValueError(f"[{desc}] 没有可用节点，无法建立索引")

        matrix = np.vstack([np.asarray(n.embedding, dtype=np.float32) for n in self.nodes])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        self.matrix = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)
        # 缓存小写正文，供关键词加权使用
        self.lower_texts = [(getattr(n, "text", "") or "").lower() for n in self.nodes]
        print(f"[{desc}] 索引就绪：{len(self.nodes)} 个节点，向量矩阵 {self.matrix.shape}")

    def _keyword_bonus(self, query: str) -> np.ndarray:
        """专有名词/缩写命中加分。

        bge-small-zh 是中文模型，对英文专有名词（AMOC 这类）的语义召回偏弱，
        加一层关键词匹配可以显著提升这类查询的命中率，属于常见的混合检索做法。
        """
        if self.keyword_boost <= 0:
            return np.zeros(len(self.nodes), dtype=np.float32)

        bonus = np.zeros(len(self.nodes), dtype=np.float32)
        for kw, weight in extract_query_keywords(query):
            for i, text in enumerate(self.lower_texts):
                if kw in text:
                    bonus[i] += weight
        return np.minimum(bonus, 0.45) * self.keyword_boost

    def retrieve(self, query: str, top_k: int = 2):
        """返回 [(node, score), ...]，score = 余弦相似度 + 关键词加分。"""
        query_vec = np.asarray(self.embed_model.get_query_embedding(query), dtype=np.float32)
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm
        scores = self.matrix @ query_vec + self._keyword_bonus(query)
        top_idx = np.argsort(-scores)[:int(top_k)]
        return [(self.nodes[i], float(scores[i])) for i in top_idx]


_STOPWORDS = {
    "what", "when", "where", "which", "while", "with", "from", "that", "this",
    "these", "those", "have", "has", "had", "does", "did", "are", "was", "were",
    "about", "into", "over", "under", "their", "there", "them", "then", "than",
    "and", "but", "for", "not", "you", "your", "how", "why", "the", "its",
}


def extract_query_keywords(query: str):
    """抽取查询关键词：全大写缩写权重更高，其余取长度 >= 4 的实词。"""
    keywords = {}
    for token in re.findall(r"[A-Za-z][A-Za-z\-']{1,}", query):
        lower = token.lower()
        if token.isupper() and 2 <= len(token) <= 10:
            keywords[lower] = max(keywords.get(lower, 0.0), 0.30)  # 缩写，权重高
        elif len(lower) >= 4 and lower not in _STOPWORDS:
            keywords[lower] = max(keywords.get(lower, 0.0), 0.10)
    return list(keywords.items())


# ---------------------------------------------------------------------------
# 4. LangChain 包装：固定 batch 分批向量化 + tqdm
# ---------------------------------------------------------------------------
def build_batched_bge_embeddings():
    """返回一个带 tqdm 进度、固定 batch 的 HuggingFaceEmbeddings。"""
    from langchain_huggingface import HuggingFaceEmbeddings

    device = resolve_device()

    class BatchedBgeEmbeddings(HuggingFaceEmbeddings):
        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            vectors = []
            with tqdm(total=len(texts), desc="Embedding 向量化", unit="段") as pbar:
                for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
                    batch = texts[start:start + EMBEDDING_BATCH_SIZE]
                    vectors.extend(super().embed_documents(batch))
                    pbar.update(len(batch))
            return vectors

        def embed_query(self, text: str) -> List[float]:
            return super().embed_query(text)

    embeddings = BatchedBgeEmbeddings(
        model_name=BGE_MODEL_PATH,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": NORMALIZE_EMBEDDINGS},
    )
    print(f"[Embedding] 模型: {BGE_MODEL_PATH} | batch_size: {EMBEDDING_BATCH_SIZE} | device: {device}")
    return embeddings, device


# ---------------------------------------------------------------------------
# 5. 轻量稀疏向量编码：用于 work_hybrid_multimodal_search 的混合检索
#    替代原 BGEM3EmbeddingFunction，避免再下载 bge-m3。
# ---------------------------------------------------------------------------
class LocalSparseEncoder:
    """基于本地 bge tokenizer 的词频稀疏向量（Milvus SPARSE_FLOAT_VECTOR）。"""

    def __init__(self) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL_PATH, local_files_only=True)

    def encode_one(self, text: str) -> dict:
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            return {}
        counter = Counter(int(t) for t in token_ids)
        max_tf = max(counter.values())
        return {token_id: float(tf) / max_tf for token_id, tf in counter.items()}

    def encode_batch(
        self,
        texts: Sequence[str],
        desc: str = "稀疏向量编码",
    ) -> List[dict]:
        return [self.encode_one(t) for t in tqdm(texts, desc=desc, unit="条")]


# ---------------------------------------------------------------------------
# 6. Milvus 连接与索引参数：兼容服务端 3.0.x 与 2.5.x
# ---------------------------------------------------------------------------
def get_milvus_version() -> str:
    """返回已安装 pymilvus 的版本字符串（不发起网络连接）。"""
    try:
        import pymilvus

        return str(pymilvus.__version__)
    except Exception:
        return "unknown"


def sparse_index_params(metric_type: str = "IP") -> dict:
    """构造稀疏索引参数。

    Milvus 3.0 的 SPARSE_INVERTED_INDEX 需要显式的 inverted_index_algo：
    - IP → SINDI
    - BM25 → DAAT_MAXSCORE
    pymilvus 2.5.x 不认识该键，因此按客户端版本决定是否传入。
    """
    params = {
        "index_type": "SPARSE_INVERTED_INDEX",
        "metric_type": metric_type,
    }
    version = get_milvus_version()
    if version != "unknown":
        major = version.split(".")[0]
        if major.isdigit() and int(major) >= 3:
            algo = "SINDI" if metric_type == "IP" else "DAAT_MAXSCORE"
            params["params"] = {"inverted_index_algo": algo}
            print(f"[Milvus] pymilvus {version}：稀疏索引使用 {algo}")
    return params

