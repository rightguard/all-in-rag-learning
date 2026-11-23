"""元数据过滤 v2：LLM 生成排序指令 → 代码侧安全排序（不执行任意代码）。

改造要点：HuggingFaceEmbeddings / DeepSeek → 本地 BGE + Qwen；
Chroma 索引落到 output/index；查询循环加 tqdm。
"""

import json
import logging

from openai import OpenAI
from tqdm.auto import tqdm

from langchain_compat import (
    AttributeInfo,
    BiliBiliLoader,
    Chroma,
    make_demo_video_docs,
    require,
)


from model_manager import (
    CHROMA_PERSIST_DIR,
    LLM_API_BASE,
    LLM_API_KEY,
    LLM_MODEL_NAME,
    build_langchain_embeddings,
)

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
Chroma = require(Chroma, "Chroma", "请安装 langchain-chroma。")

# 2. 创建向量存储
embed_model = build_langchain_embeddings()
persist_dir = f"{CHROMA_PERSIST_DIR}_metadata_filter_v2"
vectorstore = Chroma.from_documents(bili, embed_model, persist_directory=persist_dir)
print(f"Chroma 索引已保存到: {persist_dir}")

# 3. 元数据字段信息（保留以对照 v1 的字段定义）
metadata_field_info = [
    AttributeInfo(name="title", description="视频标题（字符串）", type="string"),
    AttributeInfo(name="author", description="视频作者（字符串）", type="string"),
    AttributeInfo(name="view_count", description="视频观看次数（整数）", type="integer"),
    AttributeInfo(name="length", description="视频长度（整数）", type="integer"),
]

# 4. 初始化 LLM 客户端（OpenAI 兼容，模型名原样透传）
client_kwargs = {"api_key": LLM_API_KEY}
if LLM_API_BASE:
    client_kwargs["base_url"] = LLM_API_BASE
client = OpenAI(**client_kwargs)
print(f"[LLM] 模型: {LLM_MODEL_NAME}（接口配置从环境变量读取，不回显）")

# 5. 获取所有文档用于排序
all_documents = vectorstore.similarity_search("", k=len(bili))

# 6. 执行查询示例
queries = ["时间最短的视频", "播放量最高的视频"]

for query in tqdm(queries, desc="排序指令检索", unit="条"):
    print(f"\n--- 原始查询: '{query}' ---")

    prompt = f"""你是一个智能助手，请将用户的问题转换成一个用于排序视频的JSON指令。

你需要识别用户想要排序的字段和排序方向。
- 排序字段必须是 'view_count' (观看次数) 或 'length' (时长) 之一。
- 排序方向必须是 'asc' (升序) 或 'desc' (降序) 之一。

例如:
- '时间最短的视频' 或 '哪个视频时间最短' 应转换为 {{"sort_by": "length", "order": "asc"}}
- '播放量最高的视频' 或 '哪个视频最火' 应转换为 {{"sort_by": "view_count", "order": "desc"}}

请根据以下问题生成JSON指令:
原始问题: "{query}"

JSON指令:"""

    response = client.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )

    try:
        instruction = json.loads(response.choices[0].message.content)
        print(f"--- 生成的排序指令: {instruction} ---")

        sort_by = instruction.get("sort_by")
        order = instruction.get("order")
        if sort_by in ("length", "view_count") and order in ("asc", "desc"):
            sorted_docs = sorted(
                all_documents,
                key=lambda doc: doc.metadata.get(sort_by, 0),
                reverse=(order == "desc"),
            )
            if sorted_docs:
                doc = sorted_docs[0]
                print(f"标题: {doc.metadata.get('title', '未知标题')}")
                print(f"作者: {doc.metadata.get('author', '未知作者')}")
                print(f"观看次数: {doc.metadata.get('view_count', '未知')}")
                print(f"时长: {doc.metadata.get('length', '未知')}秒")
                print("=" * 50)
            else:
                print("没有找到任何视频")
        else:
            print("生成的指令无效，无法执行排序")
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        print(f"解析或执行指令失败: {e}")
