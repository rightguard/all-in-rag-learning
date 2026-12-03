"""char7 公共模块：配置、LLM、本地 embedding、兼容导入、设备管理。

改造惯例与前几章一致：
- 凭据只从 .env 读取（QWEN_API_KEY / QWEN_API_BASE_URL），代码与日志不暴露；
- embedding 用本地 bge_small_zh_v1.5（GPU 自动选择），不再调用 OpenAI embedding；
- LangChain 1.x / 0.3.x 路径差异用候选导入兜底；
- 产物统一落到 learn/char7/output。
"""

import importlib
import os
from typing import List

import yaml
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# 1. 路径
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/mnt/e/all-in-rag"
ENV_PATH = f"{PROJECT_ROOT}/learn/.env"
CONFIG_PATH = f"{PROJECT_ROOT}/learn/config.yaml"

CHAPTER7_DIR = f"{PROJECT_ROOT}/learn/char7"
CODE_DIR = f"{CHAPTER7_DIR}/code"
OUTPUT_ROOT = f"{CHAPTER7_DIR}/output"
INDEX_DIR = f"{OUTPUT_ROOT}/index"
REPORT_DIR = f"{OUTPUT_ROOT}/report"
CHROMA_DIR = f"{INDEX_DIR}/chroma_agentic_rag"
for _p in (OUTPUT_ROOT, INDEX_DIR, REPORT_DIR):
    os.makedirs(_p, exist_ok=True)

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
LLM_MAX_TOKENS = int(MODEL_CONFIG.get("max_tokens", 10240))

# ---------------------------------------------------------------------------
# 3. 设备
# ---------------------------------------------------------------------------
def resolve_device(requested: str = REQUESTED_DEVICE) -> str:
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
# 4. 兼容导入（LangChain 1.x / 0.3.x）
# ---------------------------------------------------------------------------
def _try_import(candidates, what: str):
    for module_path, attr in candidates:
        try:
            return getattr(importlib.import_module(module_path), attr)
        except (ImportError, AttributeError, ModuleNotFoundError):
            continue
    print(f"[兼容层] 未能导入 {what}，请检查 langchain 相关依赖")
    return None

ChatOpenAI = _try_import(
    [
        ("langchain_openai", "ChatOpenAI"),
        ("langchain_community.chat_models", "ChatOpenAI"),
        ("langchain.chat_models", "ChatOpenAI"),
    ],
    "ChatOpenAI",
)

Chroma = _try_import(
    [
        ("langchain_chroma", "Chroma"),
        ("langchain_community.vectorstores", "Chroma"),
    ],
    "Chroma",
)

RecursiveCharacterTextSplitter = _try_import(
    [
        ("langchain_text_splitters", "RecursiveCharacterTextSplitter"),
        ("langchain.text_splitter", "RecursiveCharacterTextSplitter"),
    ],
    "RecursiveCharacterTextSplitter",
)

def require(obj, name: str, hint: str = ""):
    if obj is None:
        raise ImportError(f"当前环境缺少 {name}。{hint}".strip())
    return obj

# ---------------------------------------------------------------------------
# 5. LLM
# ---------------------------------------------------------------------------
def build_langchain_llm(temperature: float = None, max_tokens: int = None):
    # 别名接收，避免同名赋值让 ChatOpenAI 变成局部变量（UnboundLocalError）
    llm_cls = require(
        ChatOpenAI, "ChatOpenAI", "请安装 langchain-openai 或 langchain-community。"
    )
    kwargs = {
        "model": LLM_MODEL_NAME,
        "api_key": LLM_API_KEY,
        "temperature": float(LLM_TEMPERATURE if temperature is None else temperature),
        "max_tokens": int(LLM_MAX_TOKENS if max_tokens is None else max_tokens),
    }
    if LLM_API_BASE:
        kwargs["base_url"] = LLM_API_BASE
    print(f"[LLM] 模型: {LLM_MODEL_NAME}（接口配置从环境变量读取，不回显）")
    return llm_cls(**kwargs)

# ---------------------------------------------------------------------------
# 6. 本地 Embedding（LangChain Embeddings 接口）
# ---------------------------------------------------------------------------
try:
    from langchain_core.embeddings import Embeddings
except ImportError:  # pragma: no cover
    Embeddings = object  # type: ignore

class LocalBGEEmbeddings(Embeddings):
    """本地 BGE 的 LangChain Embeddings 实现，避免 OpenAI embedding 调用。"""

    def __init__(self, model_path: str = BGE_MODEL_PATH, device: str = None, batch_size: int = None):
        from sentence_transformers import SentenceTransformer

        self.model_path = model_path
        self.device = device or resolve_device()
        self.batch_size = int(batch_size or EMBEDDING_BATCH_SIZE)
        print(f"[Embedding] 模型: {model_path} | device: {self.device} | batch_size: {self.batch_size}")
        self.model = SentenceTransformer(model_path, device=self.device)

    def _encode(self, texts: List[str]) -> List[List[float]]:
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
            show_progress_bar=len(texts) > self.batch_size,
            convert_to_numpy=True,
        )
        return [v.tolist() for v in vectors]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._encode([text])[0]

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> List[float]:
        return self.embed_query(text)

def build_langchain_embeddings(batch_size: int = None) -> LocalBGEEmbeddings:
    return LocalBGEEmbeddings(batch_size=batch_size)

# ---------------------------------------------------------------------------
# 7. 可选 Web 搜索（没有 key 时不实例化）
# ---------------------------------------------------------------------------
def has_tavily_key() -> bool:
    return bool(os.getenv("TAVILY_API_KEY"))
