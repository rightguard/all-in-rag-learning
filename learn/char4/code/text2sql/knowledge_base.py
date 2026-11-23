"""Text2SQL 知识库：本地 BGE 向量化 DDL / Q-SQL / 描述文本，存入 Milvus。"""

import json
import os
from typing import Any, Dict, List

from pymilvus import CollectionSchema, DataType, FieldSchema, MilvusClient
from tqdm.auto import tqdm

# 兼容两种运行方式：作为包导入，或脚本直接运行
try:
    from model_manager import (
        MILVUS_URI,
        TEXT2SQL_DATA_DIR,
        build_hybrid_encoder,
        print_device_info,
        resolve_device,
    )
except ImportError:  # pragma: no cover - 从 code 目录运行时
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model_manager import (
        MILVUS_URI,
        TEXT2SQL_DATA_DIR,
        build_hybrid_encoder,
        print_device_info,
        resolve_device,
    )


class SimpleKnowledgeBase:
    """知识库（本地模型版）。"""

    def __init__(self, milvus_uri: str = MILVUS_URI):
        self.milvus_uri = milvus_uri or MILVUS_URI
        self.client = MilvusClient(uri=self.milvus_uri)
        device = resolve_device()
        print_device_info(device)
        self.embedding_function = build_hybrid_encoder("bge", device=device)
        self.collection_name = "text2sql_kb"
        self._setup_collection()

    def _setup_collection(self) -> None:
        if self.client.has_collection(self.collection_name):
            self.client.drop_collection(self.collection_name)

        fields = [
            FieldSchema(name="pk", dtype=DataType.VARCHAR, is_primary=True, auto_id=True, max_length=100),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=4096),
            FieldSchema(name="type", dtype=DataType.VARCHAR, max_length=32),
            FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_function.dim["dense"]),
        ]
        schema = CollectionSchema(fields, description="Text2SQL 知识库（本地 BGE）")
        self.client.create_collection(
            collection_name=self.collection_name, schema=schema, consistency_level="Strong"
        )
        index_params = self.client.prepare_index_params()
        index_params.add_index(field_name="dense_vector", index_type="AUTOINDEX", metric_type="IP")
        self.client.create_index(collection_name=self.collection_name, index_params=index_params)

    def load_data(self) -> None:
        os.makedirs(TEXT2SQL_DATA_DIR, exist_ok=True)
        for filename, handler in (
            ("ddl_examples.json", self._add_ddl_data),
            ("qsql_examples.json", self._add_qsql_data),
            ("db_descriptions.json", self._add_description_data),
        ):
            path = os.path.join(TEXT2SQL_DATA_DIR, filename)
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    handler(json.load(f))
        self.client.load_collection(collection_name=self.collection_name)
        print("知识库数据加载完成")

    def _add_ddl_data(self, data: List[Dict]) -> None:
        contents, types = [], []
        for item in data:
            contents.append(
                f"表名: {item.get('table_name', '')}\n"
                f"DDL: {item.get('ddl_statement', '')}\n"
                f"描述: {item.get('description', '')}"
            )
            types.append("ddl")
        self._insert_data(contents, types)

    def _add_qsql_data(self, data: List[Dict]) -> None:
        contents, types = [], []
        for item in data:
            contents.append(f"问题: {item.get('question', '')}\nSQL: {item.get('sql', '')}")
            types.append("qsql")
        self._insert_data(contents, types)

    def _add_description_data(self, data: List[Dict]) -> None:
        contents, types = [], []
        for item in data:
            content = (
                f"表名: {item.get('table_name', '')}\n"
                f"表描述: {item.get('table_description', '')}\n"
            )
            columns = item.get("columns", [])
            if columns:
                content += "字段信息:\n"
                for col in columns:
                    content += f"  - {col.get('name', '')}: {col.get('description', '')} ({col.get('type', '')})\n"
            contents.append(content)
            types.append("description")
        self._insert_data(contents, types)

    def _insert_data(self, contents: List[str], types: List[str]) -> None:
        if not contents:
            return
        embeddings = self.embedding_function.encode_text(contents)
        data_to_insert = [
            {"content": contents[i], "type": types[i], "dense_vector": embeddings[i].tolist()}
            for i in range(len(contents))
        ]
        for start in tqdm(range(0, len(data_to_insert), 50), desc="写入知识库", unit="批"):
            self.client.insert(
                collection_name=self.collection_name,
                data=data_to_insert[start:start + 50],
            )

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        self.client.load_collection(collection_name=self.collection_name)
        query_embedding = self.embedding_function.encode_text([query])[0]
        search_results = self.client.search(
            collection_name=self.collection_name,
            data=[query_embedding.tolist()],
            anns_field="dense_vector",
            search_params={"metric_type": "IP"},
            limit=top_k,
            output_fields=["content", "type"],
        )
        return [
            {"content": hit["entity"]["content"], "type": hit["entity"]["type"], "score": hit["distance"]}
            for hit in search_results[0]
        ]

    def cleanup(self) -> None:
        try:
            self.client.drop_collection(self.collection_name)
        except Exception:  # noqa: BLE001 - 清理失败不影响主流程
            pass
