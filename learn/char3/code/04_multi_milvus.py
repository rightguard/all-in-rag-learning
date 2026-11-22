"""Milvus多模态图文检索"""

import os
from glob import glob

import cv2
import numpy as np
from PIL import Image
from pymilvus import MilvusClient, FieldSchema, CollectionSchema, DataType
from tqdm.auto import tqdm

from model_manager import (
    DRAGON_IMAGE_DIR,
    IMAGE_OUTPUT_DIR,
    MILVUS_URI,
    LocalMultimodalEncoder,
    print_device_info,
    resolve_device,
)

COLLECTION_NAME = "multimodal_demo"


# 1. 编码器：siglip2_base（图像）+ bge_small_zh_v1.5（文本）
class Encoder:
    """把图像 / 图文对编码成定长向量，接口与原 Visualized_BGE 版本一致。"""

    def __init__(self, device: str):
        self.model = LocalMultimodalEncoder(device=device)

    def encode_query(self, image_path: str, text: str) -> list[float]:
        return self.model.encode_one(image_path=image_path, text=text)

    def encode_image(self, image_path: str) -> list[float]:
        return self.model.encode_one(image=image_path)

    @property
    def dim(self) -> int:
        return self.model.dim


def visualize_results(
    query_image_path: str,
    retrieved_images: list,
    img_height: int = 300,
    img_width: int = 300,
    row_count: int = 3,
) -> np.ndarray:
    """从检索到的图像列表创建一个全景图用于可视化。"""
    panoramic_width = img_width * row_count
    panoramic_height = img_height * row_count
    panoramic_image = np.full((panoramic_height, panoramic_width, 3), 255, dtype=np.uint8)
    query_display_area = np.full((panoramic_height, img_width, 3), 255, dtype=np.uint8)

    # 处理查询图像
    query_pil = Image.open(query_image_path).convert("RGB")
    query_cv = np.array(query_pil)[:, :, ::-1]
    resized_query = cv2.resize(query_cv, (img_width, img_height))
    bordered_query = cv2.copyMakeBorder(
        resized_query, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 0, 0)
    )
    query_display_area[img_height * (row_count - 1):, :] = cv2.resize(
        bordered_query, (img_width, img_height)
    )
    cv2.putText(
        query_display_area, "Query", (10, panoramic_height - 20),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2,
    )

    # 处理检索到的图像
    for i, img_path in enumerate(retrieved_images):
        row, col = i // row_count, i % row_count
        start_row, start_col = row * img_height, col * img_width

        retrieved_pil = Image.open(img_path).convert("RGB")
        retrieved_cv = np.array(retrieved_pil)[:, :, ::-1]
        resized_retrieved = cv2.resize(retrieved_cv, (img_width - 4, img_height - 4))
        bordered_retrieved = cv2.copyMakeBorder(
            resized_retrieved, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        panoramic_image[start_row:start_row + img_height, start_col:start_col + img_width] = (
            bordered_retrieved
        )

        cv2.putText(
            panoramic_image, str(i), (start_col + 10, start_row + 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
        )

    return np.hstack([query_display_area, panoramic_image])


def main() -> None:
    # 2. 初始化客户端
    print("--> 正在初始化编码器和 Milvus 客户端...")
    device = resolve_device()
    print_device_info(device)
    encoder = Encoder(device)

    print(f"--> Milvus 连接地址: {MILVUS_URI}")
    milvus_client = MilvusClient(uri=MILVUS_URI)

    # 3. 创建 Milvus Collection
    print(f"\n--> 正在创建 Collection '{COLLECTION_NAME}'")
    if milvus_client.has_collection(COLLECTION_NAME):
        milvus_client.drop_collection(COLLECTION_NAME)
        print(f"已删除已存在的 Collection: '{COLLECTION_NAME}'")

    # 排除 query.png：它是查询图，不应进入被检索的图库
    image_list = sorted(
        p for p in glob(os.path.join(DRAGON_IMAGE_DIR, "*.png"))
        if not os.path.basename(p).lower().startswith("query")
    )
    if not image_list:
        raise FileNotFoundError(f"在 {DRAGON_IMAGE_DIR} 中未找到任何 .png 图像。")
    print(f"图库图片数: {len(image_list)}（已排除 query*.png）")
    dim = encoder.dim

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
        FieldSchema(name="image_path", dtype=DataType.VARCHAR, max_length=512),
    ]
    schema = CollectionSchema(fields, description="多模态图文检索")
    print("Schema 结构:")
    print(schema)

    milvus_client.create_collection(collection_name=COLLECTION_NAME, schema=schema)
    print(f"成功创建 Collection: '{COLLECTION_NAME}'")

    # 4. 准备并插入数据
    print(f"\n--> 正在向 '{COLLECTION_NAME}' 插入数据")
    data_to_insert = []
    for image_path in tqdm(image_list, desc="生成图像嵌入", unit="张"):
        vector = encoder.encode_image(image_path)
        data_to_insert.append({"vector": vector, "image_path": image_path})

    if data_to_insert:
        with tqdm(total=1, desc=f"写入 Milvus ({len(data_to_insert)} 条)", unit="次") as pbar:
            result = milvus_client.insert(collection_name=COLLECTION_NAME, data=data_to_insert)
            pbar.update(1)
        print(f"成功插入 {result['insert_count']} 条数据。")

    # 5. 创建索引
    print(f"\n--> 正在为 '{COLLECTION_NAME}' 创建索引")
    index_params = milvus_client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 256},
    )
    milvus_client.create_index(collection_name=COLLECTION_NAME, index_params=index_params)
    print("成功为向量字段创建 HNSW 索引。")
    milvus_client.load_collection(collection_name=COLLECTION_NAME)
    print("已加载 Collection 到内存中。")

    # 6. 执行多模态检索
    print(f"\n--> 正在 '{COLLECTION_NAME}' 中执行检索")
    query_image_path = os.path.join(DRAGON_IMAGE_DIR, "query.png")
    query_text = "一条龙"
    query_vector = encoder.encode_query(image_path=query_image_path, text=query_text)

    with tqdm(total=1, desc="Milvus 向量检索", unit="次") as pbar:
        search_results = milvus_client.search(
            collection_name=COLLECTION_NAME,
            data=[query_vector],
            output_fields=["image_path"],
            limit=5,
            search_params={"metric_type": "COSINE", "params": {"ef": 128}},
        )[0]
        pbar.update(1)

    retrieved_images = []
    print("检索结果:")
    for i, hit in enumerate(search_results):
        print(
            f"  Top {i + 1}: ID={hit['id']}, 距离={hit['distance']:.4f}, "
            f"路径='{hit['entity']['image_path']}'"
        )
        retrieved_images.append(hit["entity"]["image_path"])

    # 7. 可视化与清理
    print("\n--> 正在可视化结果并清理资源")
    if not retrieved_images:
        print("没有检索到任何图像。")
    else:
        panoramic_image = visualize_results(query_image_path, retrieved_images)
        combined_image_path = f"{IMAGE_OUTPUT_DIR}/04_multi_milvus_search_result.png"
        cv2.imwrite(combined_image_path, panoramic_image)
        print(f"结果图像已保存到: {combined_image_path}")

    milvus_client.release_collection(collection_name=COLLECTION_NAME)
    print(f"已从内存中释放 Collection: '{COLLECTION_NAME}'")
    milvus_client.drop_collection(COLLECTION_NAME)
    print(f"已删除 Collection: '{COLLECTION_NAME}'")


if __name__ == "__main__":
    main()
