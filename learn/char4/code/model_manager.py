"""char4 公共模块：路径、模型、LLM、向量、Milvus 统一管理。

改造惯例与 char3 一致：
- 全部使用 WSL Linux 路径（/mnt/e/...），与当前工作目录无关；
- 所有产物落到 learn/char4/output 下，按类型分目录；
- 模型一律使用本地权重，不联网下载；
- LLM 走 .env 的 Qwen（OpenAI 兼容接口），不硬编码 DeepSeek；
- 统一 tqdm 进度显示；Milvus 连接与稀疏索引参数可配置、按版本自适应。
"""

import glob
import json
import os
from collections import Counter
from typing import Any, Dict, List, Sequence

import numpy as np
import yaml
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# 1. 路径常量（WSL）
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/mnt/e/all-in-rag"
ENV_PATH = f"{PROJECT_ROOT}/learn/.env"
CONFIG_PATH = f"{PROJECT_ROOT}/learn/config.yaml"

DATA_DIR = f"{PROJECT_ROOT}/data"
CODE_DIR = f"{PROJECT_ROOT}/code"
LEARN_DIR = f"{PROJECT_ROOT}/learn"
CHAPTER4_DIR = f"{LEARN_DIR}/char4"

# 本地模型（只有这两个，绝不联网下载）
BGE_MODEL_PATH = f"{PROJECT_ROOT}/model/bge_small_zh_v1.5"
SIGLIP2_MODEL_PATH = f"{PROJECT_ROOT}/model/siglip2_base"

# 输入数据
DRAGON_IMAGE_DIR = f"{DATA_DIR}/C3/dragon"
DRAGON_METADATA_PATH = f"{DATA_DIR}/C4/metadata/dragon.json"
AI_CORPUS_PATH = f"{DATA_DIR}/C4/txt/ai.txt"

# 输出全部归到 learn/char4/output
OUTPUT_ROOT = f"{CHAPTER4_DIR}/output"
INDEX_DIR = f"{OUTPUT_ROOT}/index"
IMAGE_DIR = f"{OUTPUT_ROOT}/image"
REPORT_DIR = f"{OUTPUT_ROOT}/report"
DB_DIR = f"{OUTPUT_ROOT}/db"
FAISS_INDEX_PATH = f"{INDEX_DIR}/faiss_index"
CHROMA_PERSIST_DIR = f"{INDEX_DIR}/chroma_db"
TEXT2SQL_DATA_DIR = f"{REPORT_DIR}/text2sql"

# Milvus 连接地址：可由环境变量覆盖
MILVUS_URI = os.getenv("MILVUS_URI", "http://localhost:19530")

# 读取配置
load_dotenv(ENV_PATH, override=False)
with open(CONFIG_PATH, "r", encoding="utf-8") as _f:
    CONFIG = yaml.safe_load(_f) or {}

EMBEDDING_CONFIG = CONFIG.get("embedding", {})
MODEL_CONFIG = CONFIG.get("model", {})
EMBEDDING_BATCH_SIZE = int(EMBEDDING_CONFIG.get("batch_size", 32))
NORMALIZE_EMBEDDINGS = bool(EMBEDDING_CONFIG.get("normalize_embeddings", True))
REQUESTED_DEVICE = str(EMBEDDING_CONFIG.get("device", "auto")).strip().lower()

LLM_MODEL_NAME = os.getenv("MODEL_NAME") or MODEL_CONFIG.get("name", "qwen3.7-flash")
LLM_API_KEY = os.getenv("QWEN_API_KEY") or "EMPTY"
LLM_API_BASE = os.getenv("QWEN_API_BASE_URL") or ""

SPARSE_MAX_FEATURES = 10000
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "be", "been", "this", "that", "it", "as",
    "的", "了", "和", "与", "在", "是", "有", "为", "对", "中", "一个",
}


def ensure_dirs() -> None:
    """模块导入时自动建好所有输出目录，脚本里直接写文件即可。"""
    for path in (OUTPUT_ROOT, INDEX_DIR, IMAGE_DIR, REPORT_DIR, DB_DIR, TEXT2SQL_DATA_DIR):
        os.makedirs(path, exist_ok=True)


ensure_dirs()


# ---------------------------------------------------------------------------
# 2. 设备与日志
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


def print_device_info(device: str) -> None:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        idx = torch.cuda.current_device()
        print(
            f"[GPU] 使用设备: {device} | 显卡: {torch.cuda.get_device_name(idx)} "
            f"| 显存: {torch.cuda.get_device_properties(idx).total_memory / 1024 ** 3:.1f} GiB "
            f"| 可见 GPU 数: {torch.cuda.device_count()}"
        )
    else:
        print("[CPU] 使用设备: cpu（未检测到可用 CUDA）")


# ---------------------------------------------------------------------------
# 3. 数据兜底
# ---------------------------------------------------------------------------
def ensure_dragon_metadata(
    metadata_path: str = DRAGON_METADATA_PATH,
    image_dir: str = DRAGON_IMAGE_DIR,
) -> str:
    """dragon.json 缺失时按图片目录自动生成（排除 query*.png）。"""
    if os.path.exists(metadata_path):
        return metadata_path
    os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
    images = sorted(
        p for p in glob.glob(os.path.join(image_dir, "*.png"))
        if not os.path.basename(p).lower().startswith("query")
    )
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
    print(f"[数据] 自动生成占位元数据: {metadata_path}（{len(records)} 条）")
    return metadata_path


def load_dragon_metadata(metadata_path: str = DRAGON_METADATA_PATH) -> List[Dict[str, Any]]:
    """读取龙类元数据，并把教程里的相对 path 规范化为 WSL 绝对路径。

    补齐后的 dragon.json 里 path 形如 ``../../data/C3/dragon/dragon02.png``
    （相对教程原目录），直接写进 Milvus 只是一个无效字符串；这里统一取文件名
    再拼到真实图片目录，保证展示与后续取图都能用。
    """
    ensure_dragon_metadata(metadata_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    for item in records:
        raw_path = str(item.get("path", ""))
        if raw_path.startswith("/"):
            continue
        filename = os.path.basename(raw_path.replace("\\", "/"))
        item["path"] = os.path.join(DRAGON_IMAGE_DIR, filename) if filename else raw_path
    return records


def dragon_category_filter(metadata_path: str = DRAGON_METADATA_PATH) -> str:
    """优先用教程定义的龙类 category，与真实数据取交集；无交集时退化为全部。

    真实 dragon.json 除 western_dragon/chinese_dragon/movie_character 外，
    还有 dinosaur / cartoon_dinosaur / animal 等干扰项。保留教程的过滤语义
    （只看三种"龙"），才能真正演示"向量检索 + 标量过滤"的效果。
    """
    preferred = ("western_dragon", "chinese_dragon", "movie_character")
    try:
        actual = {str(item.get("category")) for item in load_dragon_metadata(metadata_path) if item.get("category")}
    except Exception as exc:  # noqa: BLE001 - 数据异常时退化为不过滤
        print(f"[数据] 读取 category 失败，跳过过滤: {exc}")
        return ""
    if not actual:
        return ""
    chosen = [c for c in preferred if c in actual] or sorted(actual)
    expr = "category in [" + ", ".join(json.dumps(c) for c in chosen) + "]"
    print(f"[数据] 过滤类别: {chosen}（数据中共 {len(actual)} 类）")
    return expr


_AI_CORPUS_FALLBACK = """人工智能的缺陷与需要克服的问题

数据依赖与偏见：人工智能系统高度依赖训练数据，数据中的历史偏见会被模型学习并放大，导致在招聘、信贷、司法等场景出现不公平决策。

缺乏因果推理：当前主流模型主要基于统计相关性，难以理解真正的因果关系，面对分布外场景时容易做出错误推断。

可解释性不足：深度神经网络的决策过程往往不透明，医疗、金融等高风险场景需要模型给出可追溯、可验证的理由。

鲁棒性与对抗攻击：模型对输入扰动较为敏感，对抗样本可能诱导模型产生完全错误的输出。

幻觉问题：生成式模型会编造看似合理但实际错误的事实，在知识问答场景中尤其需要外部知识库与事实校验机制。

算力与能耗成本：大模型训练与推理需要大量 GPU 资源，带来显著的经济成本与环境压力。

隐私与安全：训练数据可能包含敏感信息，模型存在记忆与泄露风险，需要差分隐私、联邦学习等技术保护。

持续学习与灾难性遗忘：模型在吸收新知识时容易遗忘旧知识，难以像人类一样持续稳定地学习。

常识与物理世界理解：模型缺乏对物理世界的真实体验，在空间推理、常识判断上仍明显弱于人类。

对齐与价值安全：让模型行为符合人类意图与伦理规范仍是开放问题，需要人类反馈强化学习等技术持续改进。
"""


def ensure_ai_corpus(path: str = AI_CORPUS_PATH) -> str:
    """教程里的 ai.txt 不存在时生成占位语料，保证重排脚本可跑。"""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(_AI_CORPUS_FALLBACK)
    print(f"[数据] 自动生成占位语料: {path}")
    return path


# ---------------------------------------------------------------------------
# 4. LangChain LLM：Qwen OpenAI 兼容接口
# ---------------------------------------------------------------------------
def build_langchain_llm(temperature: float = None, max_tokens: int = None):
    """构造 LangChain ChatOpenAI，模型名原样透传，适配任意 OpenAI 兼容服务。

    兼容两种来源：langchain-openai（首选）或 langchain-community 的 ChatOpenAI。
    """
    from langchain_compat import ChatOpenAI, require

    ChatOpenAI = require(
        ChatOpenAI,
        "ChatOpenAI",
        "请安装 langchain-openai（pip install langchain-openai）或 langchain-community。",
    )

    kwargs: Dict[str, Any] = {
        "model": LLM_MODEL_NAME,
        "api_key": LLM_API_KEY,
        "temperature": float(LLM_CONFIG_TEMP if temperature is None else temperature),
        "max_tokens": int(LLM_CONFIG_MAX_TOKENS if max_tokens is None else max_tokens),
    }
    if LLM_API_BASE:
        # base_url 是 openai_api_base 的通用别名，langchain-openai 与 community 版都识别
        kwargs["base_url"] = LLM_API_BASE
    print(f"[LLM] 模型: {LLM_MODEL_NAME}（接口配置从环境变量读取，不回显）")
    return ChatOpenAI(**kwargs)


LLM_CONFIG_TEMP = float(MODEL_CONFIG.get("temperature", 0.5))
LLM_CONFIG_MAX_TOKENS = int(MODEL_CONFIG.get("max_tokens", 10240))


# ---------------------------------------------------------------------------
# 5. LangChain Embeddings：本地 BGE，绕开 HuggingFaceEmbeddings 版本差异
# ---------------------------------------------------------------------------
class LocalBGEEmbeddings(Embeddings):
    """LangChain Embeddings 接口实现，底层直接调用本地 sentence-transformers。"""

    def __init__(self, model_path: str = BGE_MODEL_PATH, device: str = None, batch_size: int = None):
        from sentence_transformers import SentenceTransformer

        self.model_path = model_path
        self.device = device or resolve_device()
        self.batch_size = int(batch_size or EMBEDDING_BATCH_SIZE)
        print(f"[Embedding] 模型: {model_path} | device: {self.device} | batch_size: {self.batch_size}")
        self.model = SentenceTransformer(model_path, device=self.device)

    def _encode(self, texts: Sequence[str]) -> List[List[float]]:
        vecs = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        return np.asarray(vecs, dtype=np.float32).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._encode([text])[0]

    # LangChain 新版本异步接口（同步实现即可）
    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> List[float]:
        return self.embed_query(text)


def build_langchain_embeddings(batch_size: int = None) -> LocalBGEEmbeddings:
    return LocalBGEEmbeddings(batch_size=batch_size)


# ---------------------------------------------------------------------------
# 6. 混合检索编码器：本地 BGE 密集 + tokenizer 词频稀疏
# ---------------------------------------------------------------------------
def text_tokens(text: str) -> List[str]:
    """简单分词：中文按字+二元词，英文按单词，均为小写。"""
    import re

    text = str(text).lower()
    words = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", text)
    bigrams = [words[i] + words[i + 1] for i in range(len(words) - 1)]
    return [w for w in words + bigrams if w and w not in STOPWORDS]


class LocalHybridEncoder:
    """兼容 BGE-M3 调用习惯的本地编码器：返回 dense 与 sparse 两路向量。"""

    def __init__(self, model_path: str = BGE_MODEL_PATH, device: str = None, batch_size: int = None):
        from sentence_transformers import SentenceTransformer

        self.model_path = model_path
        self.device = device or resolve_device()
        self.batch_size = int(batch_size or EMBEDDING_BATCH_SIZE)
        print(f"[Embedding] 模型: {model_path} | device: {self.device} | batch_size: {self.batch_size}")
        self.model = SentenceTransformer(model_path, device=self.device)
        self.dense_dim = int(self.model.get_sentence_embedding_dimension())
        self.vocab: Counter = Counter()
        self.fitted = False

    @property
    def dim(self) -> Dict[str, int]:
        return {"dense": self.dense_dim, "sparse": SPARSE_MAX_FEATURES}

    def fit_sparse(self, texts: Sequence[str]) -> None:
        self.vocab = Counter()
        for text in tqdm(texts, desc="稀疏词表统计", unit="条"):
            self.vocab.update(text_tokens(text))
        self.fitted = True
        print(f"[稀疏] 词表大小: {len(self.vocab)}")

    def encode_dense(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                list(texts),
                batch_size=self.batch_size,
                normalize_embeddings=NORMALIZE_EMBEDDINGS,
                convert_to_numpy=True,
                show_progress_bar=True,
            ),
            dtype=np.float32,
        )

    def encode_sparse(self, texts: Sequence[str]) -> List[Dict[int, float]]:
        if not self.fitted:
            self.fit_sparse(texts)
        result = []
        for text in tqdm(texts, desc="稀疏向量编码", unit="条"):
            counts = Counter(text_tokens(text))
            vec: Dict[int, float] = {}
            for token, cnt in counts.items():
                idx = abs(hash(token)) % SPARSE_MAX_FEATURES
                vec[idx] = vec.get(idx, 0.0) + float(cnt)
            result.append(vec)
        return result

    def __call__(self, texts: Sequence[str]) -> Dict[str, Any]:
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if not self.fitted:
            self.fit_sparse(texts)
        return {"dense": self.encode_dense(texts), "sparse": self.encode_sparse(texts)}

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        """text2sql 模块只需要密集向量时的便捷接口。"""
        if isinstance(texts, str):
            texts = [texts]
        return self.encode_dense(texts)


class LocalSigLIPHybridEncoder(LocalHybridEncoder):
    """SigLIP 文本密集向量 + TF-IDF 稀疏向量（替代远程 SigLIP + sklearn TF-IDF）。"""

    def __init__(self, model_path: str = SIGLIP2_MODEL_PATH, device: str = None, batch_size: int = None):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.model_path = model_path
        self.device = device or resolve_device()
        self.batch_size = int(batch_size or 8)
        print(f"[模型] 加载 SigLIP: {model_path} | device: {self.device}")
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(self.device)
        self.model.eval()
        self.vocab = Counter()
        self.fitted = False
        with torch.no_grad():
            inputs = self.processor(text=["test"], padding="max_length", return_tensors="pt")
            text_inputs = {k: v.to(self.device) for k, v in inputs.items() if k != "pixel_values"}
            out = self.model.text_model(**text_inputs)
            self.dense_dim = int(out.pooler_output.shape[-1])
        print(f"[模型] SigLIP 文本维度: {self.dense_dim}")

    def encode_dense(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        vectors = []
        texts = list(texts)
        with torch.no_grad():
            for start in tqdm(range(0, len(texts), self.batch_size), desc="SigLIP 文本编码", unit="批"):
                batch = texts[start:start + self.batch_size]
                inputs = self.processor(text=batch, padding="max_length", truncation=True, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items() if k != "pixel_values"}
                out = self.model.text_model(**inputs)
                emb = torch.nn.functional.normalize(out.pooler_output, p=2, dim=1)
                vectors.extend(emb.cpu().numpy())
        return np.asarray(vectors, dtype=np.float32)


def build_hybrid_encoder(kind: str = "bge", device: str = None) -> LocalHybridEncoder:
    """kind: bge / siglip。"""
    if kind.lower().startswith("siglip"):
        return LocalSigLIPHybridEncoder(device=device)
    return LocalHybridEncoder(device=device)


# ---------------------------------------------------------------------------
# 7. Milvus 版本自适应
# ---------------------------------------------------------------------------
def get_milvus_version() -> str:
    try:
        import pymilvus

        return str(getattr(pymilvus, "__version__", "unknown"))
    except Exception:  # noqa: BLE001
        return "unknown"


def sparse_index_params(metric_type: str = "IP") -> dict:
    """Milvus 3.x 的 SPARSE_INVERTED_INDEX 需要显式倒排算法，2.x 不识别该键。"""
    params: Dict[str, Any] = {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": metric_type}
    version = get_milvus_version()
    parts = version.split(".")
    major = 0
    if parts and parts[0].isdigit():
        major = int(parts[0])
    if major >= 3:
        params["params"] = {"inverted_index_algo": "SINDI" if metric_type == "IP" else "DAAT_MAXSCORE"}
    print(f"[Milvus] 客户端版本 {version}，稀疏索引参数: {params}")
    return params
