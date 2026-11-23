"""基于嵌入相似度的路由：问题向量与路由描述向量做余弦匹配。

改造要点：HuggingFaceEmbeddings 远程模型名 → 本地 BGE；ChatDeepSeek → Qwen；
演示循环加 tqdm。
"""

import numpy as np
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from tqdm.auto import tqdm

from langchain_compat import cosine_similarity_matrix
from model_manager import build_langchain_embeddings, build_langchain_llm

# 1. 定义路由描述
sichuan_route_prompt = "你是一位处理川菜的专家。用户的问题是关于麻辣、辛香、重口味的菜肴，例如水煮鱼、麻婆豆腐、鱼香肉丝、宫保鸡丁、花椒、海椒等。"
cantonese_route_prompt = "你是一位处理粤菜的专家。用户的问题是关于清淡、鲜美、原汁原味的菜肴，例如白切鸡、老火靓汤、虾饺、云吞面等。"

route_prompts = [sichuan_route_prompt, cantonese_route_prompt]
route_names = ["川菜", "粤菜"]

# 本地 BGE 向量化路由描述
embeddings = build_langchain_embeddings()
route_prompt_embeddings = embeddings.embed_documents(route_prompts)
print(f"已定义 {len(route_names)} 个路由: {', '.join(route_names)}")

# 2. 定义不同路由的目标链
llm = build_langchain_llm(temperature=0)

sichuan_chain = (
    PromptTemplate.from_template("你是一位川菜大厨。请用正宗的川菜做法，回答关于「{query}」的问题。")
    | llm
    | StrOutputParser()
)
cantonese_chain = (
    PromptTemplate.from_template("你是一位粤菜大厨。请用经典的粤菜做法，回答关于「{query}」的问题。")
    | llm
    | StrOutputParser()
)
route_map = {"川菜": sichuan_chain, "粤菜": cantonese_chain}
print("川菜和粤菜的处理链创建成功。\n")


# 3. 创建路由函数
def route(info):
    query_embedding = embeddings.embed_query(info["query"])
    similarity_scores = cosine_similarity_matrix(query_embedding, route_prompt_embeddings)
    chosen_route_name = route_names[int(np.argmax(similarity_scores))]
    print(f"路由决策: 检测到问题与“{chosen_route_name}”最相似。")
    return route_map[chosen_route_name].invoke(info)


full_chain = RunnableLambda(route)

# 4. 运行演示查询
demo_queries = [
    "水煮鱼怎么做才嫩？",
    "如何做一碗清淡的云吞面？",
    "麻婆豆腐的核心调料是什么？",
]

for i, query in enumerate(tqdm(demo_queries, desc="嵌入路由演示", unit="条"), 1):
    print(f"\n--- 问题 {i}: {query} ---")
    try:
        print(f"回答: {full_chain.invoke({'query': query})}")
    except Exception as e:
        print(f"执行错误: {e}")
