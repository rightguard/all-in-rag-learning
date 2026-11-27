import os
from typing import Any, Dict

import yaml
from dotenv import load_dotenv
from tqdm.auto import tqdm

PROJECT_ROOT = "/mnt/e/all-in-rag"
ENV_PATH = f"{PROJECT_ROOT}/learn/.env"
CONFIG_PATH = f"{PROJECT_ROOT}/learn/config.yaml"

OUTPUT_ROOT = f"{PROJECT_ROOT}/learn/char5/output"
os.makedirs(OUTPUT_ROOT, exist_ok=True)

# 本地模型（如需在本章加载 embedding）
BGE_MODEL_PATH = f"{PROJECT_ROOT}/model/bge_small_zh_v1.5"

load_dotenv(ENV_PATH, override=False)
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f) or {}

MODEL_CONFIG = CONFIG.get("model", {})
EMBEDDING_CONFIG = CONFIG.get("embedding", {})
REQUESTED_DEVICE = str(EMBEDDING_CONFIG.get("device", "auto")).strip().lower()

LLM_MODEL_NAME = os.getenv("MODEL_NAME") or MODEL_CONFIG.get("name", "qwen3.7-flash")
LLM_API_KEY = os.getenv("QWEN_API_KEY") or "EMPTY"
LLM_API_BASE = os.getenv("QWEN_API_BASE_URL") or ""
LLM_TEMPERATURE = float(MODEL_CONFIG.get("temperature", 0.5))
LLM_MAX_TOKENS = int(MODEL_CONFIG.get("max_tokens", 10240))


# ---------------------------------------------------------------------------
# 设备探测（GPU 状态可见）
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
    """打印 GPU/CPU 状态并返回设备名。"""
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
# LLM 构造：LangChain 与原生 openai SDK 两种
# ---------------------------------------------------------------------------
def build_langchain_llm(temperature: float = None, max_tokens: int = None):
    """LangChain ChatOpenAI，模型名原样透传，适配任意 OpenAI 兼容服务。"""
    ChatOpenAI = None
    for module_path in ("langchain_openai", "langchain_community.chat_models", "langchain.chat_models"):
        try:
            import importlib
            ChatOpenAI = getattr(importlib.import_module(module_path), "ChatOpenAI")
            break
        except (ImportError, AttributeError):
            continue
    if ChatOpenAI is None:
        raise ImportError("当前环境缺少 ChatOpenAI，请安装 langchain-openai 或 langchain-community。")

    kwargs: Dict[str, Any] = {
        "model": LLM_MODEL_NAME,
        "api_key": LLM_API_KEY,
        "temperature": float(LLM_TEMPERATURE if temperature is None else temperature),
        "max_tokens": int(LLM_MAX_TOKENS if max_tokens is None else max_tokens),
    }
    if LLM_API_BASE:
        kwargs["base_url"] = LLM_API_BASE
    print(f"[LLM] 模型: {LLM_MODEL_NAME}（接口配置从环境变量读取，不回显）")
    return ChatOpenAI(**kwargs)


def build_openai_client():
    """原生 openai SDK 客户端，供 function calling 使用。"""
    from openai import OpenAI

    kwargs: Dict[str, Any] = {"api_key": LLM_API_KEY}
    if LLM_API_BASE:
        kwargs["base_url"] = LLM_API_BASE
    print(f"[LLM] 模型: {LLM_MODEL_NAME}（接口配置从环境变量读取，不回显）")
    return OpenAI(**kwargs)


def call_with_progress(desc: str, fn, *args, **kwargs):
    """单次模型调用的 tqdm 包装，让等待过程可见。"""
    with tqdm(total=1, desc=desc, unit="次") as pbar:
        result = fn(*args, **kwargs)
        pbar.update(1)
    return result
