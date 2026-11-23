"""混合检索 v2：本地 SigLIP 文本向量 + 词频稀疏向量 + Milvus RRF 融合。

改造要点：远程 google/siglip-base-patch16-256-multilingual → 本地 siglip2_base；
TF-IDF 稀疏编码 → 本地 tokenizer 词频；其余与 01_hybrid_search.py 一致。
"""

import numpy as np
from pymilvus import (
    AnnSearchRequest,
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    MilvusClient,
    RRFRanker,
    connections,
)
from tqdm.auto import tqdm

from model_manager import (
    EMBEDDING_BATCH_SIZE,
    MILVUS_URI,
    build_hybrid_encoder,
    dragon_category_filter,
    load_dragon_metadata,
    print_device_info,
    resolve_device,
    sparse_index_params,
)

# 1. 初始化设置
COLLECTION_NAME = "dragon_siglip_demo"
BATCH_SIZE = EMBEDDING_BATCH_SIZE

# 2. 连接 Milvus 并初始化本地 SigLIP 编码器
print(f"--> 正在连接到 Milvus: {MILVUS_URI}")
connections.connect(uri=MILVUS_URI)

device = resolve_device()
print_device_info(device)
print("--> 正在初始化本地 SigLIP 编码器...")
ef = build_hybrid_encoder("siglip", device=device)
print(f"--> 编码器初始化完成。密集向量维度: {ef.dim['dense']}")

# 3. 创建 Collection
milvus_client = MilvusClient(uri=MILVUS_URI)
if milvus_client.has_collection(COLLECTION_NAME):
    print(f"--> 正在删除已存在的 Collection '{COLLECTION_NAME}'...")
    milvus_client.drop_collection(COLLECTION_NAME)

fields = [
    FieldSchema(name="pk", dtype=DataType.VARCHAR, is_primary=True, auto_id=True, max_length=100),
    FieldSchema(name="img_id", dtype=DataType.VARCHAR, max_length=100),
    FieldSchema(name="path", dtype=DataType.VARCHAR, max_length=256),
    FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=256),
    FieldSchema(name="description", dtype=DataType.VARCHAR, max_length=4096),
    FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=64),
    FieldSchema(name="location", dtype=DataType.VARCHAR, max_length=128),
    FieldSchema(name="environment", dtype=DataType.VARCHAR, max_length=64),
    FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
    FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=ef.dim["dense"]),
]

if not milvus_client.has_collection(COLLECTION_NAME):
    print(f"--> 正在创建 Collection '{COLLECTION_NAME}'...")
    schema = CollectionSchema(fields, description="使用本地 SigLIP 的龙混合检索示例")
    collection = Collection(name=COLLECTION_NAME, schema=schema, consistency_level="Strong")
    print("--> Collection 创建成功。")

    print("--> 正在为新集合创建索引...")
    collection.create_index("sparse_vector", sparse_index_params("IP"))
    print("稀疏向量索引创建成功。")
    collection.create_index("dense_vector", {"index_type": "AUTOINDEX", "metric_type": "IP"})
    print("密集向量索引创建成功。")

collection = Collection(COLLECTION_NAME)

# 4. 加载数据并插入
collection.load()
print(f"--> Collection '{COLLECTION_NAME}' 已加载到内存。")

if collection.is_empty:
    print("--> Collection 为空，开始插入数据...")
    dataset = load_dragon_metadata()

    docs, metadata = [], []
    for item in dataset:
        parts = [
            item.get("title", ""),
            item.get("description", ""),
            item.get("location", ""),
            item.get("environment", ""),
        ]
        docs.append(" ".join(filter(None, parts)))
        metadata.append(item)
    print(f"--> 数据加载完成，共 {len(docs)} 条。")

    print("--> 正在生成混合向量嵌入...")
    embeddings = ef(docs)
    dense_vectors = np.asarray(embeddings["dense"], dtype=np.float32).tolist()
    sparse_vectors = embeddings["sparse"]
    print("--> 向量生成完成。")

    columns = ["img_id", "path", "title", "description", "category", "location", "environment"]
    print("--> 正在分批插入数据...")
    for start in tqdm(range(0, len(docs), BATCH_SIZE), desc="写入 Milvus", unit="批"):
        end = min(start + BATCH_SIZE, len(docs))
        batch = [[] for _ in columns]
        for key, item in zip(columns, batch):
            item.extend([m.get(key, "") for m in metadata[start:end]])
        collection.insert(batch + [sparse_vectors[start:end], dense_vectors[start:end]])
    collection.flush()
    print(f"--> 数据插入完成，总数: {collection.num_entities}")
else:
    print(f"--> Collection 中已有 {collection.num_entities} 条数据，跳过插入。")

# 5. 执行搜索
search_query = "悬崖上的巨龙"
search_filter = dragon_category_filter()
top_k = 5

print(f"\n{'=' * 20} 开始混合搜索 {'=' * 20}")
print(f"查询: '{search_query}'")
print(f"过滤器: '{search_filter or '(无)'}")

query_embeddings = ef([search_query])
dense_vec = np.asarray(query_embeddings["dense"][0], dtype=np.float32)
sparse_vec = query_embeddings["sparse"][0]

print("\n=== 向量信息 ===")
print(f"密集向量维度: {len(dense_vec)}")
print(f"密集向量前5个元素: {dense_vec[:5]}")
print(f"密集向量范数: {np.linalg.norm(dense_vec):.4f}")
print(f"\n稀疏向量非零元素数量: {len(sparse_vec)}")
print("稀疏向量前5个非零元素:")
for idx, val in list(sorted(sparse_vec.items(), key=lambda x: -x[1]))[:5]:
    print(f"  - 索引: {idx}, 值: {val:.4f}")
print(f"\n稀疏向量密度: {len(sparse_vec) / ef.dim['sparse'] * 100:.8f}%")

search_params = {"metric_type": "IP", "params": {}}
output_fields = ["title", "path", "description", "category", "location", "environment"]


def show_results(label: str, result_set) -> None:
    print(f"\n--- {label} ---")
    for i, hit in enumerate(result_set, 1):
        desc = str(hit.entity.get("description") or "")[:100]
        print(f"{i}. {hit.entity.get('title')} (Score: {hit.distance:.4f})")
        print(f"    路径: {hit.entity.get('path')}")
        print(f"    描述: {desc}...")


show_results(
    "[单独] 密集向量搜索结果",
    collection.search([dense_vec.tolist()], "dense_vector", search_params, top_k,
                      expr=search_filter, output_fields=output_fields)[0],
)
show_results(
    "[单独] 稀疏向量搜索结果",
    collection.search([sparse_vec], "sparse_vector", search_params, top_k,
                      expr=search_filter, output_fields=output_fields)[0],
)

print("\n--- [混合] 稀疏+密集向量搜索结果 ---")
dense_req = AnnSearchRequest([dense_vec.tolist()], "dense_vector", search_params, limit=top_k)
sparse_req = AnnSearchRequest([sparse_vec], "sparse_vector", search_params, limit=top_k)
results = collection.hybrid_search(
    [sparse_req, dense_req],
    rerank=RRFRanker(k=60),
    limit=top_k,
    output_fields=output_fields,
)[0]
show_results("[混合] RRF 融合结果", results)

# 6. 清理资源
milvus_client.release_collection(collection_name=COLLECTION_NAME)
print(f"已从内存中释放 Collection: '{COLLECTION_NAME}'")
milvus_client.drop_collection(COLLECTION_NAME)
print(f"已删除 Collection: '{COLLECTION_NAME}'")
