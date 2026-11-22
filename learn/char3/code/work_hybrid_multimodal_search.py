# 混合多模态检索

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image
from pymilvus import (
    AnnSearchRequest,
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    RRFRanker,
    connections,
    MilvusClient,
)
from tqdm.auto import tqdm

from model_manager import (
    DRAGON_IMAGE_DIR,
    DRAGON_METADATA_PATH,
    ensure_dragon_metadata,
    MILVUS_URI,
    LocalMultimodalEncoder,
    LocalSparseEncoder,
    IMAGE_OUTPUT_DIR,
    print_device_info,
    resolve_device,
    sparse_index_params,
)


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

    def get_text_content(self, img: DragonImage) -> str:
        parts = [img.title, img.description, img.location, img.environment]
        if img.combat_details:
            parts.extend(img.combat_details.get("combat_style", []))
            parts.extend(img.combat_details.get("abilities_used", []))
        if img.scene_info:
            parts.append(img.scene_info.get("time_of_day", ""))
        return " ".join(filter(None, parts))


class HybridTextEncoder:
    """本地文本编码：复用 bge 的密集向量 + bge tokenizer 的稀疏词频向量。"""

    def __init__(self, multimodal_encoder: LocalMultimodalEncoder):
        self.mm = multimodal_encoder
        self.sparse_encoder = LocalSparseEncoder()

    @property
    def dense_dim(self) -> int:
        return self.mm.text_dim

    def encode_text_hybrid(self, texts: List[str]) -> Dict[str, Any]:
        return {
            "dense": self.mm.encode_text_batch(texts, desc="文本密集向量"),
            "sparse": self.sparse_encoder.encode_batch(texts, desc="文本稀疏向量"),
        }


class HybridMultimodalEncoder:
    """混合多模态编码器：图像+文本融合向量 + 文本稀疏/密集向量。"""

    def __init__(self, device: str):
        self.visual_model = LocalMultimodalEncoder(device=device)
        self.text_encoder = HybridTextEncoder(self.visual_model)
        print(f"文本密集向量维度: {self.text_encoder.dense_dim}")

    def encode_multimodal(self, image_path: str, text: str) -> list[float]:
        return self.visual_model.encode_one(image=image_path, text=text)

    def encode_text_hybrid(self, text: str) -> dict:
        embeddings = self.text_encoder.encode_text_hybrid([text])
        return {
            "sparse": embeddings["sparse"],
            "dense": embeddings["dense"],
        }

    def encode_query(
        self,
        image_path: str = None,
        text: str = None,
        mode: str = "multimodal",
    ) -> dict:
        result = {}
        if mode in ["multimodal", "all"] and image_path and text:
            result["multimodal"] = self.encode_multimodal(image_path, text)
        if mode in ["hybrid", "dense", "sparse", "all"] and text:
            text_embeddings = self.encode_text_hybrid(text)
            result["dense"] = text_embeddings["dense"][0]
            result["sparse"] = text_embeddings["sparse"][0]
        return result


def visualize_results(
    query_image_path: str,
    retrieved_results: list,
    search_mode: str,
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
            query_display_area, "Query", (10, panoramic_height - 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2,
        )
        cv2.putText(
            query_display_area, search_mode, (10, panoramic_height - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 0), 2,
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


class HybridMultimodalSearcher:
    """混合多模态搜索系统。"""

    def __init__(
        self,
        data_dir: str,
        metadata_path: str,
        collection_name: str,
        milvus_uri: str,
    ):
        self.data_dir = data_dir
        self.metadata_path = metadata_path
        self.collection_name = collection_name
        self.milvus_uri = milvus_uri

        print("--> 正在初始化数据集...")
        ensure_dragon_metadata(metadata_path, data_dir)
        self.dataset = DragonDataset(data_dir, metadata_path)
        print(f"加载了 {len(self.dataset.images)} 张龙类图像")

        print("--> 正在初始化混合多模态编码器...")
        device = resolve_device()
        print_device_info(device)
        self.encoder = HybridMultimodalEncoder(device=device)

        print(f"--> 正在连接到 Milvus: {milvus_uri}")
        connections.connect(uri=milvus_uri)
        self.milvus_client = MilvusClient(uri=milvus_uri)
        self.collection = None

    def create_collection(self):
        print(f"--> 正在创建 Collection '{self.collection_name}'")
        if self.milvus_client.has_collection(self.collection_name):
            self.milvus_client.drop_collection(self.collection_name)
            print(f"已删除已存在的 Collection: '{self.collection_name}'")

        sample_text = self.dataset.get_text_content(self.dataset.images[0])
        sample_path = self.dataset.images[0].path
        multimodal_dim = len(self.encoder.encode_multimodal(sample_path, sample_text))
        dense_dim = self.encoder.text_encoder.dense_dim

        print(f"多模态向量维度: {multimodal_dim} | 文本密集向量维度: {dense_dim}")

        fields = [
            FieldSchema(name="pk", dtype=DataType.VARCHAR, is_primary=True, auto_id=True, max_length=100),
            FieldSchema(name="img_id", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="image_path", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="description", dtype=DataType.VARCHAR, max_length=4096),
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="location", dtype=DataType.VARCHAR, max_length=128),
            FieldSchema(name="environment", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="multimodal_vector", dtype=DataType.FLOAT_VECTOR, dim=multimodal_dim),
            FieldSchema(name="text_sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
            FieldSchema(name="text_dense_vector", dtype=DataType.FLOAT_VECTOR, dim=dense_dim),
        ]
        schema = CollectionSchema(fields, description="混合多模态龙类图像检索")
        self.collection = Collection(
            name=self.collection_name, schema=schema, consistency_level="Strong"
        )
        print("--> Collection 创建成功")

        print("--> 正在创建索引...")
        self.collection.create_index(
            "multimodal_vector",
            {"index_type": "HNSW", "metric_type": "COSINE", "params": {"M": 16, "efConstruction": 256}},
        )
        # 按 pymilvus 客户端版本自适应：3.x 传 inverted_index_algo=SINDI，
        # 2.5.x 不传该键，避免与服务端 3.0 / 2.5 任一组合冲突。
        self.collection.create_index(
            "text_sparse_vector",
            sparse_index_params(metric_type="IP"),
        )
        self.collection.create_index(
            "text_dense_vector",
            {"index_type": "AUTOINDEX", "metric_type": "IP"},
        )
        self.collection.load()
        print(f"--> Collection '{self.collection_name}' 已加载到内存")

    def insert_data(self):
        if not self.collection.is_empty:
            print(f"--> Collection 中已有 {self.collection.num_entities} 条数据，跳过插入")
            return

        print("--> Collection 为空，开始插入数据...")
        img_ids, image_paths, titles, descriptions = [], [], [], []
        categories, locations, environments = [], [], []
        multimodal_vectors, text_sparse_vectors, text_dense_vectors = [], [], []

        for img_data in tqdm(self.dataset.images, desc="生成向量嵌入", unit="张"):
            text_content = self.dataset.get_text_content(img_data)
            multimodal_vector = self.encoder.encode_multimodal(img_data.path, text_content)
            text_embeddings = self.encoder.encode_text_hybrid(text_content)

            img_ids.append(img_data.img_id)
            image_paths.append(img_data.path)
            titles.append(img_data.title)
            descriptions.append(img_data.description)
            categories.append(img_data.category)
            locations.append(img_data.location)
            environments.append(img_data.environment)
            multimodal_vectors.append(multimodal_vector)
            text_sparse_vectors.append(text_embeddings["sparse"][0])
            text_dense_vectors.append(text_embeddings["dense"][0])

        with tqdm(total=1, desc=f"写入 Milvus ({len(img_ids)} 条)", unit="次") as pbar:
            self.collection.insert([
                img_ids, image_paths, titles, descriptions, categories,
                locations, environments, multimodal_vectors,
                text_sparse_vectors, text_dense_vectors,
            ])
            pbar.update(1)
        self.collection.flush()
        print(f"--> 数据插入完成，总数: {self.collection.num_entities}")

    def search(self, query_image_path: str, query_text: str, mode: str = "hybrid", top_k: int = 5) -> list:
        ip_params = {"metric_type": "IP", "params": {}}
        cosine_params = {"metric_type": "COSINE", "params": {"ef": 128}}
        output_fields = ["img_id", "image_path", "title", "description", "category", "location", "environment"]

        if mode == "multimodal":
            query_vector = self.encoder.encode_multimodal(query_image_path, query_text)
            results = self.collection.search(
                [query_vector], "multimodal_vector", param=cosine_params,
                limit=top_k, output_fields=output_fields,
            )[0]
        elif mode == "dense":
            dense_vec = self.encoder.encode_query(text=query_text, mode="dense")["dense"]
            results = self.collection.search(
                [dense_vec], "text_dense_vector", param=ip_params,
                limit=top_k, output_fields=output_fields,
            )[0]
        elif mode == "sparse":
            sparse_vec = self.encoder.encode_query(text=query_text, mode="sparse")["sparse"]
            results = self.collection.search(
                [sparse_vec], "text_sparse_vector", param=ip_params,
                limit=top_k, output_fields=output_fields,
            )[0]
        elif mode == "hybrid":
            query_emb = self.encoder.encode_query(text=query_text, mode="hybrid")
            rerank = RRFRanker(k=60)
            dense_req = AnnSearchRequest([query_emb["dense"]], "text_dense_vector", ip_params, limit=top_k)
            sparse_req = AnnSearchRequest([query_emb["sparse"]], "text_sparse_vector", ip_params, limit=top_k)
            results = self.collection.hybrid_search(
                [sparse_req, dense_req], rerank=rerank, limit=top_k, output_fields=output_fields
            )[0]
        else:
            raise ValueError(f"未知检索模式: {mode}")

        return results

    def compare_search_modes(self, query_image_path: str, query_text: str, top_k: int = 5):
        modes = ["multimodal", "dense", "sparse", "hybrid"]
        results = {}

        print(f"\n{'=' * 50}")
        print(f"查询图像: {query_image_path}")
        print(f"查询文本: {query_text}")
        print(f"{'=' * 50}")

        for mode in tqdm(modes, desc="对比四种检索模式", unit="模式"):
            print(f"\n--- [{mode.upper()}] 搜索结果 ---")
            search_results = self.search(query_image_path, query_text, mode, top_k)
            mode_results = []
            for i, hit in enumerate(search_results):
                print(f"{i + 1}. {hit.entity.get('title')} (Score: {hit.distance:.4f})")
                print(f"    路径: {hit.entity.get('image_path')}")
                mode_results.append({
                    "image_path": hit.entity.get("image_path"),
                    "distance": hit.distance,
                    "title": hit.entity.get("title"),
                })
            results[mode] = mode_results

        return results

    def visualize_comparison(self, query_image_path: str, query_text: str, top_k: int = 3):
        for mode in tqdm(["multimodal", "dense", "sparse", "hybrid"], desc="可视化各模式结果", unit="模式"):
            results = self.search(query_image_path, query_text, mode, top_k)
            retrieved_results = [
                {"image_path": hit.entity.get("image_path"), "distance": hit.distance}
                for hit in results
            ]
            if retrieved_results:
                panoramic_image = visualize_results(query_image_path, retrieved_results, mode.upper())
                output_path = f"{IMAGE_OUTPUT_DIR}/work_hybrid_{mode}_search_result.png"
                cv2.imwrite(output_path, panoramic_image)
                print(f"{mode.upper()} 搜索结果已保存到: {output_path}")

    def cleanup(self):
        if self.collection:
            self.collection.release()
            print(f"已从内存中释放 Collection: '{self.collection_name}'")
            self.milvus_client.drop_collection(self.collection_name)
            print(f"已删除 Collection: '{self.collection_name}'")


def main() -> None:
    collection_name = "hybrid_multimodal_dragon_demo"
    searcher = HybridMultimodalSearcher(
        DRAGON_IMAGE_DIR,
        DRAGON_METADATA_PATH,
        collection_name,
        MILVUS_URI,
    )

    try:
        searcher.create_collection()
        searcher.insert_data()

        query_image_path = os.path.join(DRAGON_IMAGE_DIR, "query.png")
        query_text = "悬崖上的巨龙"

        searcher.compare_search_modes(query_image_path, query_text, top_k=3)
        searcher.visualize_comparison(query_image_path, query_text, top_k=3)

        print(f"\n{'=' * 50}")
        print("搜索模式分析:")
        print("- MULTIMODAL: 结合图像和文本的多模态向量检索")
        print("- DENSE: 基于语义的密集向量检索")
        print("- SPARSE: 基于关键词的稀疏向量检索")
        print("- HYBRID: 稀疏+密集向量 RRF 融合检索")
        print(f"{'=' * 50}")
    finally:
        searcher.cleanup()


if __name__ == "__main__":
    main()
