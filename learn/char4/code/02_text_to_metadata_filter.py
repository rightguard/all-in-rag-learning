"""自查询检索器：自然语言 → 元数据过滤条件。

改造要点：HuggingFaceEmbeddings 远程模型名 → 本地 BGE；ChatDeepSeek → Qwen；
Chroma 索引落到 learn/char4/output/index；查询循环加 tqdm。
"""

import logging

from tqdm.auto import tqdm

from langchain_compat import (
    AttributeInfo,
    BiliBiliLoader,
    Chroma,
    ChromaTranslator,
    SelfQueryRetriever,
    make_demo_video_docs,
    require,
)
from model_manager import CHROMA_PERSIST_DIR, build_langchain_embeddings, build_langchain_llm

logging.basicConfig(level=logging.INFO)

# 1. 初始化视频数据
video_urls = [
    "https://www.bilibili.com/video/BV1Bo4y1A7FU",
    "https://www.bilibili.com/video/BV1ug4y157xA",
    "https://www.bilibili.com/video/BV1yh411V7ge",
]

bili = []
if BiliBiliLoader is None:
    print("[数据] 环境未安装 bilibili-api-python，使用内置示例视频数据继续演示")
    bili = make_demo_video_docs()
else:
    try:
        loader = BiliBiliLoader(video_urls=video_urls)
        with tqdm(total=len(video_urls), desc="加载 B 站视频", unit="个") as pbar:
            for doc in loader.load():
                original = doc.metadata
                doc.metadata = {
                    "title": original.get("title", "未知标题"),
                    "author": original.get("owner", {}).get("name", "未知作者"),
                    "source": original.get("bvid", "未知ID"),
                    "view_count": original.get("stat", {}).get("view", 0),
                    "length": original.get("duration", 0),
                }
                bili.append(doc)
                pbar.update(1)
    except Exception as e:
        print(f"加载 BiliBili 视频失败: {e}")

if not bili:
    print("[数据] B 站数据不可用，改用内置示例视频数据继续演示")
    bili = make_demo_video_docs()

AttributeInfo = require(AttributeInfo, "AttributeInfo", "请安装 langchain-classic。")
SelfQueryRetriever = require(SelfQueryRetriever, "SelfQueryRetriever", "请安装 langchain-classic。")
Chroma = require(Chroma, "Chroma", "请安装 langchain-chroma。")

# 2. 创建向量存储（本地模型 + 固定落盘路径）
embed_model = build_langchain_embeddings()
persist_dir = f"{CHROMA_PERSIST_DIR}_metadata_filter"
vectorstore = Chroma.from_documents(bili, embed_model, persist_directory=persist_dir)
print(f"Chroma 索引已保存到: {persist_dir}")

# 3. 配置元数据字段信息
metadata_field_info = [
    AttributeInfo(name="title", description="视频标题（字符串）", type="string"),
    AttributeInfo(name="author", description="视频作者（字符串）", type="string"),
    AttributeInfo(name="view_count", description="视频观看次数（整数）", type="integer"),
    AttributeInfo(name="length", description="视频长度（整数）", type="integer"),
]

# 4. 创建自查询检索器（Qwen OpenAI 兼容接口）
llm = build_langchain_llm(temperature=0)
# 显式指定 Chroma 翻译器：绕过 _get_builtin_translator() 的自动探测
# （自动探测会 import DatabricksVectorSearch，缺依赖时直接抛 ImportError）
retriever = SelfQueryRetriever.from_llm(
    llm=llm,
    vectorstore=vectorstore,
    document_contents="记录视频标题、作者、观看次数等信息的视频元数据",
    metadata_field_info=metadata_field_info,
    structured_query_translator=ChromaTranslator(),
    enable_limit=True,
    verbose=True,
)

# 5. 执行查询示例
queries = ["时间最短的视频", "时长大于600秒的视频"]

for query in tqdm(queries, desc="自查询检索", unit="条"):
    print(f"\n--- 查询: '{query}' ---")
    results = retriever.invoke(query)
    if results:
        for doc in results:
            print(f"标题: {doc.metadata.get('title', '未知标题')}")
            print(f"作者: {doc.metadata.get('author', '未知作者')}")
            print(f"观看次数: {doc.metadata.get('view_count', '未知')}")
            print(f"时长: {doc.metadata.get('length', '未知')}秒")
            print("=" * 50)
    else:
        print("未找到匹配的视频")
