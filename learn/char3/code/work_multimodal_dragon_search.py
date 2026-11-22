# 龙类图像多模态检索


import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image
from pymilvus import DataType, FieldSchema, CollectionSchema, MilvusClient
from tqdm.auto import tqdm

from model_manager import (
    DRAGON_IMAGE_DIR,
    DRAGON_METADATA_PATH,
    ensure_dragon_metadata,
    MILVUS_URI,
    LocalMultimodalEncoder,
    IMAGE_OUTPUT_DIR,
    print_device_info,
    resolve_device,
)

COLLECTION_NAME = "multimodal_dragon_demo"


@dataclass
class DragonImage:
    """龙类图像数据类"""

    img_id: str
    path: str
    title: str
    description: str
    category: str
    location: str
    environment: str
    combat_details: Dict[str, Any] = None
    scene_info: Dict[str, Any] = None


class DragonDataset:
    """龙类图像数据集管理类"""

    def __init__(self, data_dir: str, metadata_path: str):
        self.data_dir = data_dir
        self.metadata_path = metadata_path
        self.images: List[DragonImage] = []
        self._load_metadata()

    def _load_metadata(self):
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            for img_data in data:
                if not img_data["path"].startswith(self.data_dir):
                    img_data["path"] = os.path.join(
                        self.data_dir, img_data["path"].split("/")[-1]
                    )
                self.images.append(DragonImage(**img_data))

    def get_image_paths(self) -> List[str]:
        return [img.path for img in self.images]

    def get_metadata_by_path(self, path: str) -> DragonImage:
        for img in self.images:
            if img.path == path:
                return img
        return None

    def get_text_content(self, img: DragonImage) -> str:
        parts = [img.title, img.description, img.location, img.environment]
        if img.combat_details:
            parts.extend(img.combat_details.get("combat_style", []))
            parts.extend(img.combat_details.get("abilities_used", []))
        if img.scene_info:
            parts.append(img.scene_info.get("time_of_day", ""))
        return " ".join(filter(None, parts))


class Encoder:
    """编码器：接口与原 Visualized_BGE 版本保持一致。"""

    def __init__(self, device: str):
        self.model = LocalMultimodalEncoder(device=device)

    def encode_query(self, image_path: str = None, text: str = None) -> list[float]:
        if not image_path and not text:
            raise ValueError("必须提供图像路径或文本内容")
        return self.model.encode_one(image_path=image_path, text=text)

    def encode_multimodal(self, image_path: str, text: str) -> list[float]:
        return self.model.encode_one(image=image_path, text=text)

    @property
    def dim(self) -> int:
        return self.model.dim


def visualize_results(
    query_image_path: str,
    retrieved_results: list,
    img_height: int = 300,
    img_width: int = 300,
    row_count: int = 3,
) -> np.ndarray:
    panoramic_width = img_width * row_count
    panoramic_height = img_height * row_count
    panoramic_image = np.full((panoramic_height, panoramic_width, 3), 255, dtype=np.uint8)
    query_display_area = np.full((panoramic_height, img_width, 3), 255, dtype=np.uint8)

    if query_image_path and os.path.exists(query_image_path):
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

    for i, result in enumerate(retrieved_results):
        row, col = i // row_count, i % row_count
        start_row, start_col = row * img_height, col * img_width

        img_path = result["image_path"]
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
            panoramic_image, f"{i + 1}", (start_col + 10, start_row + 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
        )
        cv2.putText(
            panoramic_image, f"{result['distance']:.3f}",
            (start_col + 10, start_row + img_height - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
        )

    return np.hstack([query_display_area, panoramic_image])


def main() -> None:
    # 1. 初始化数据集和编码器
    print("--> 正在初始化数据集...")
    ensure_dragon_metadata(DRAGON_METADATA_PATH, DRAGON_IMAGE_DIR)
    dataset = DragonDataset(DRAGON_IMAGE_DIR, DRAGON_METADATA_PATH)
    print(f"加载了 {len(dataset.images)} 张龙类图像")

    print("--> 正在初始化编码器和 Milvus 客户端...")
    device = resolve_device()
    print_device_info(device)
    encoder = Encoder(device)
    print(f"--> Milvus 连接地址: {MILVUS_URI}")
    milvus_client = MilvusClient(uri=MILVUS_URI)

    # 2. 创建 Milvus Collection
    print(f"\n--> 正在创建 Collection '{COLLECTION_NAME}'")
    if milvus_client.has_collection(COLLECTION_NAME):
        milvus_client.drop_collection(COLLECTION_NAME)
        print(f"已删除已存在的 Collection: '{COLLECTION_NAME}'")

    dim = encoder.dim
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
        FieldSchema(name="img_id", dtype=DataType.VARCHAR, max_length=100),
        FieldSchema(name="image_path", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="description", dtype=DataType.VARCHAR, max_length=4096),
        FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="location", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="environment", dtype=DataType.VARCHAR, max_length=64),
    ]
    schema = CollectionSchema(fields, description="多模态龙类图像检索")
    milvus_client.create_collection(collection_name=COLLECTION_NAME, schema=schema)
    print(f"成功创建 Collection: '{COLLECTION_NAME}' (dim={dim})")

    # 3. 准备并插入数据
    print(f"\n--> 正在向 '{COLLECTION_NAME}' 插入数据")
    data_to_insert = []
    for img_data in tqdm(dataset.images, desc="生成多模态嵌入", unit="张"):
        text_content = dataset.get_text_content(img_data)
        vector = encoder.encode_multimodal(img_data.path, text_content)
        data_to_insert.append(
            {
                "vector": vector,
                "img_id": img_data.img_id,
                "image_path": img_data.path,
                "title": img_data.title,
                "description": img_data.description,
                "category": img_data.category,
                "location": img_data.location,
                "environment": img_data.environment,
            }
        )

    if data_to_insert:
        with tqdm(total=1, desc=f"写入 Milvus ({len(data_to_insert)} 条)", unit="次") as pbar:
            result = milvus_client.insert(collection_name=COLLECTION_NAME, data=data_to_insert)
            pbar.update(1)
        print(f"成功插入 {result['insert_count']} 条数据。")

    # 4. 创建索引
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

    output_fields = [
        "img_id", "image_path", "title", "description",
        "category", "location", "environment",
    ]
    search_params = {"metric_type": "COSINE", "params": {"ef": 128}}

    # 5. 示例1：图像+文本查询
    query_image_path = os.path.join(DRAGON_IMAGE_DIR, "query.png")
    query_text = "悬崖上的巨龙"
    query_vector = encoder.encode_query(image_path=query_image_path, text=query_text)
    print(f"\n=== 多模态查询（图像+文本）===")
    print(f"查询图像: {query_image_path}")
    print(f"查询文本: {query_text}")

    with tqdm(total=1, desc="多模态检索", unit="次") as pbar:
        search_results = milvus_client.search(
            collection_name=COLLECTION_NAME,
            data=[query_vector],
            output_fields=output_fields,
            limit=6,
            search_params=search_params,
        )[0]
        pbar.update(1)

    retrieved_results = []
    print("检索结果:")
    for i, hit in enumerate(search_results):
        print(f"  Top {i + 1}: ID={hit['id']}, 距离={hit['distance']:.4f}")
        print(f"    标题: {hit['entity']['title']}")
        print(f"    类别: {hit['entity']['category']}")
        print(f"    路径: {hit['entity']['image_path']}")
        retrieved_results.append(
            {"image_path": hit["entity"]["image_path"], "distance": hit["distance"]}
        )

    # 6. 示例2：纯文本查询
    text_query_vector = encoder.encode_query(text=query_text)
    print(f"\n=== 纯文本查询 ===")
    with tqdm(total=1, desc="文本检索", unit="次") as pbar:
        text_results = milvus_client.search(
            collection_name=COLLECTION_NAME,
            data=[text_query_vector],
            output_fields=output_fields,
            limit=3,
            search_params=search_params,
        )[0]
        pbar.update(1)
    for i, hit in enumerate(text_results):
        print(f"  Top {i + 1}: {hit['entity']['title']} (距离: {hit['distance']:.4f})")

    # 7. 示例3：纯图像查询
    image_query_vector = encoder.encode_query(image_path=query_image_path)
    print(f"\n=== 纯图像查询 ===")
    with tqdm(total=1, desc="图像检索", unit="次") as pbar:
        image_results = milvus_client.search(
            collection_name=COLLECTION_NAME,
            data=[image_query_vector],
            output_fields=output_fields,
            limit=3,
            search_params=search_params,
        )[0]
        pbar.update(1)
    for i, hit in enumerate(image_results):
        print(f"  Top {i + 1}: {hit['entity']['title']} (距离: {hit['distance']:.4f})")
        print(f"    路径: {hit['entity']['image_path']}")

    # 8. 可视化与清理
    print("\n--> 正在可视化结果并清理资源")
    if retrieved_results:
        panoramic_image = visualize_results(query_image_path, retrieved_results)
        combined_image_path = f"{IMAGE_OUTPUT_DIR}/work_multimodal_search.png"
        cv2.imwrite(combined_image_path, panoramic_image)
        print(f"结果图像已保存到: {combined_image_path}")

    milvus_client.release_collection(collection_name=COLLECTION_NAME)
    print(f"已从内存中释放 Collection: '{COLLECTION_NAME}'")
    milvus_client.drop_collection(COLLECTION_NAME)
    print(f"已删除 Collection: '{COLLECTION_NAME}'")


if __name__ == "__main__":
    main()
