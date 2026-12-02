import asyncio
import os
from typing import Any, List

import yaml
from dotenv import load_dotenv
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# 1. 路径
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/mnt/e/all-in-rag"
ENV_PATH = f"{PROJECT_ROOT}/learn/.env"
CONFIG_PATH = f"{PROJECT_ROOT}/learn/config.yaml"

CHAPTER6_DIR = f"{PROJECT_ROOT}/learn/char6"
CODE_DIR = f"{CHAPTER6_DIR}/code"
OUTPUT_ROOT = f"{CHAPTER6_DIR}/output"
REPORT_DIR = f"{OUTPUT_ROOT}/report"
INDEX_DIR = f"{OUTPUT_ROOT}/index"
for _p in (OUTPUT_ROOT, REPORT_DIR, INDEX_DIR):
    os.makedirs(_p, exist_ok=True)

# 输入数据（沿用第 3 章的 IPCC 报告）
C3_PDF_PATH = f"{PROJECT_ROOT}/data/C3/pdf/IPCC_AR6_WGII_Chapter03.pdf"
# 教程自带评估数据集（code 目录下），新生成的数据集写到 output
DATASET_PATH = f"{CODE_DIR}/c6_response_eval_dataset.json"
GENERATED_DATASET_PATH = f"{REPORT_DIR}/c6_response_eval_dataset.json"

# 本地模型（本机只有这两个）
BGE_MODEL_PATH = f"{PROJECT_ROOT}/model/bge_small_zh_v1.5"

# ---------------------------------------------------------------------------
# 2. 配置
# ---------------------------------------------------------------------------
load_dotenv(ENV_PATH, override=False)
with open(CONFIG_PATH, "r", encoding="utf-8") as _f:
    CONFIG = yaml.safe_load(_f) or {}

MODEL_CONFIG = CONFIG.get("model", {})
EMBEDDING_CONFIG = CONFIG.get("embedding", {})
REQUESTED_DEVICE = str(EMBEDDING_CONFIG.get("device", "auto")).strip().lower()
EMBEDDING_BATCH_SIZE = int(EMBEDDING_CONFIG.get("batch_size", 32))
NORMALIZE_EMBEDDINGS = bool(EMBEDDING_CONFIG.get("normalize_embeddings", True))

LLM_MODEL_NAME = os.getenv("MODEL_NAME") or MODEL_CONFIG.get("name", "qwen3.7-flash")
LLM_API_KEY = os.getenv("QWEN_API_KEY") or "EMPTY"
LLM_API_BASE = os.getenv("QWEN_API_BASE_URL") or ""
LLM_TEMPERATURE = float(MODEL_CONFIG.get("temperature", 0.5))
LLM_TOP_P = float(MODEL_CONFIG.get("top_p", 0.9))
LLM_MAX_TOKENS = int(MODEL_CONFIG.get("max_tokens", 10240))


# ---------------------------------------------------------------------------
# 3. 设备
# ---------------------------------------------------------------------------
def resolve_device(requested: str = REQUESTED_DEVICE) -> str:
    """选择可用设备；cuda 不可用时自动回退 cpu。"""
    import torch

    req = (requested or "auto").strip().lower()
    if req in ("cuda", "gpu") and torch.cuda.is_available():
        return "cuda"
    if req == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def print_device_info(device: str = None) -> str:
    import torch

    device = device or resolve_device()
    if device.startswith("cuda") and torch.cuda.is_available():
        idx = torch.cuda.current_device()
        print(
            f"[GPU] 使用设备: {device} | 显卡: {torch.cuda.get_device_name(idx)} "
            f"| 显存: {torch.cuda.get_device_properties(idx).total_memory / 1024 ** 3:.1f} GiB "
            f"| 可见 GPU 数: {torch.cuda.device_count()}"
        )
    else:
        print("[CPU] 使用设备: cpu（未检测到可用 CUDA）")
    return device


# ---------------------------------------------------------------------------
# 4. PDF 提取（PyMuPDF，避免 pypdf 乱码）
# ---------------------------------------------------------------------------
def read_pdf_text(pdf_path: str = C3_PDF_PATH, desc: str = "提取 PDF 文本") -> str:
    try:
        import pymupdf as fitz
    except ImportError:  # 旧版本只有 fitz
        import fitz

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF 不存在: {pdf_path}")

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


# ---------------------------------------------------------------------------
# 5. LLM：CustomLLM + openai SDK（模型名原样透传）
# ---------------------------------------------------------------------------
def build_llm(temperature: float = None, max_tokens: int = None):
    import openai
    from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata
    from llama_index.core.llms.callbacks import llm_completion_callback
    from pydantic import PrivateAttr

    model_name = LLM_MODEL_NAME
    temp = float(LLM_TEMPERATURE if temperature is None else temperature)
    max_tok = int(LLM_MAX_TOKENS if max_tokens is None else max_tokens)
    # 关键：openai SDK 默认 timeout 600s，某个请求挂起时会"卡十分钟"；
    # 收紧到 90s 且只重试 1 次，让失败快速暴露而不是死等
    client_kwargs = {
        "api_key": LLM_API_KEY,
        "timeout": float(os.getenv("LLM_TIMEOUT", "90")),
        "max_retries": int(os.getenv("LLM_MAX_RETRIES", "1")),
    }
    if LLM_API_BASE:
        client_kwargs["base_url"] = LLM_API_BASE

    class OpenAICompatLLM(CustomLLM):
        _client: Any = PrivateAttr()

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._client = openai.OpenAI(**client_kwargs)

        @property
        def metadata(self) -> LLMMetadata:
            return LLMMetadata(
                context_window=32768,
                num_output=max_tok,
                model_name=model_name,
                is_chat_model=True,
            )

        def _chat(self, prompt: str) -> str:
            resp = self._client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temp,
                top_p=LLM_TOP_P,
                max_tokens=max_tok,
            )
            return resp.choices[0].message.content or ""

        @llm_completion_callback()
        def complete(self, prompt: str, formatted: bool = False, **kwargs) -> CompletionResponse:
            return CompletionResponse(text=self._chat(prompt))

        @llm_completion_callback()
        def stream_complete(self, prompt: str, formatted: bool = False, **kwargs):
            response = self.complete(prompt, formatted=formatted, **kwargs)

            def _gen():
                yield response

            return _gen()

        # 评估器走 async 接口，显式实现，避免基类默认实现差异
        async def acomplete(self, prompt: str, formatted: bool = False, **kwargs) -> CompletionResponse:
            return await asyncio.to_thread(self.complete, prompt, formatted, **kwargs)

        async def astream_complete(self, prompt: str, formatted: bool = False, **kwargs):
            response = await self.acomplete(prompt, formatted=formatted, **kwargs)
            return response

    print(f"[LLM] 模型: {model_name} | temperature: {temp}（接口配置从环境变量读取，不回显）")
    return OpenAICompatLLM()


# ---------------------------------------------------------------------------
# 6. Embedding：本地 BGE，自定义 BaseEmbedding 绕开版本差异
# ---------------------------------------------------------------------------
def build_llamaindex_embeddings(batch_size: int = None):
    from llama_index.core.embeddings import BaseEmbedding
    from pydantic import PrivateAttr
    from sentence_transformers import SentenceTransformer

    bs = int(batch_size or EMBEDDING_BATCH_SIZE)
    device = resolve_device()
    model_path = BGE_MODEL_PATH
    do_normalize = NORMALIZE_EMBEDDINGS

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
            # 放到线程池，避免阻塞事件循环（评估阶段是并发调用）
            return await asyncio.to_thread(self._get_text_embedding, text)

        def _get_query_embedding(self, query: str) -> List[float]:
            return self._get_text_embedding(query)

        async def _aget_query_embedding(self, query: str) -> List[float]:
            return await asyncio.to_thread(self._get_query_embedding, query)

        def get_text_embedding_batch(self, texts, show_progress: bool = False, **kwargs):
            return self._encode(texts)

    print(f"[Embedding] 模型: {model_path} | device: {device} | batch_size: {bs}")
    return LocalBgeEmbedding(), device


# ---------------------------------------------------------------------------
# 7. 节点向量化（真实进度，避免 VectorStoreIndex 重算时无输出）
# ---------------------------------------------------------------------------
def embed_nodes_with_progress(nodes, embed_model, batch_size: int = None, desc: str = "节点向量化"):
    bs = int(batch_size or EMBEDDING_BATCH_SIZE)
    total = len(nodes)
    print(f"[{desc}] 共 {total} 个节点，开始分批向量化...")
    with tqdm(total=total, desc=desc, unit="条") as pbar:
        for start in range(0, total, bs):
            batch = nodes[start:start + bs]
            texts = [n.get_content() for n in batch]
            vectors = embed_model.get_text_embedding_batch(texts, show_progress=False)
            for node, vec in zip(batch, vectors):
                node.embedding = vec
            pbar.update(len(batch))
    return nodes
