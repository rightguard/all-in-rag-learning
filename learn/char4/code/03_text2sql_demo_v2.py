"""Text2SQL 知识库版：本地 BGE 向量化 Q-SQL 示例与表结构，存入 Milvus。

改造要点：远程 BGE-M3 / bge-small-zh → 本地 bge_small_zh_v1.5；
Milvus 地址可配置；知识库 JSON 与演示数据库落到 output；向量化加 tqdm。
"""

import json
import os
import sqlite3
from typing import Any, Dict, List

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    MilvusClient,
    connections,
)
from tqdm.auto import tqdm

from model_manager import (
    DB_DIR,
    MILVUS_URI,
    TEXT2SQL_DATA_DIR,
    build_hybrid_encoder,
    print_device_info,
    resolve_device,
)


class SimpleKnowledgeBase:
    """简化的知识库，使用本地 BGE 向量检索。"""

    def __init__(self, milvus_uri: str = MILVUS_URI):
        self.milvus_uri = milvus_uri
        self.collection_name = "text2sql_knowledge_base"
        self.milvus_client = None
        self.collection = None

        device = resolve_device()
        print_device_info(device)
        self.embedding_function = build_hybrid_encoder("bge", device=device)

        self.sql_examples: List[Dict[str, Any]] = []
        self.table_schemas: List[Dict[str, Any]] = []
        self.data_loaded = False

    def connect_milvus(self) -> bool:
        print(f"--> 连接 Milvus: {self.milvus_uri}")
        connections.connect(uri=self.milvus_uri)
        self.milvus_client = MilvusClient(uri=self.milvus_uri)
        return True

    def create_collection(self) -> bool:
        if not self.milvus_client:
            self.connect_milvus()
        if self.milvus_client.has_collection(self.collection_name):
            self.milvus_client.drop_collection(self.collection_name)

        fields = [
            FieldSchema(name="pk", dtype=DataType.VARCHAR, is_primary=True, auto_id=True, max_length=100),
            FieldSchema(name="content_type", dtype=DataType.VARCHAR, max_length=50),
            FieldSchema(name="question", dtype=DataType.VARCHAR, max_length=1000),
            FieldSchema(name="sql", dtype=DataType.VARCHAR, max_length=2000),
            FieldSchema(name="description", dtype=DataType.VARCHAR, max_length=1000),
            FieldSchema(name="table_name", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_function.dim["dense"]),
        ]
        schema = CollectionSchema(fields, description="Text2SQL 知识库（本地 BGE）")
        self.collection = Collection(name=self.collection_name, schema=schema, consistency_level="Strong")
        self.collection.create_index("embedding", {"index_type": "AUTOINDEX", "metric_type": "IP", "params": {}})
        return True

    def load_data(self) -> None:
        os.makedirs(TEXT2SQL_DATA_DIR, exist_ok=True)
        self.load_sql_examples(TEXT2SQL_DATA_DIR)
        self.load_table_schemas(TEXT2SQL_DATA_DIR)
        self.vectorize_and_store()
        self.data_loaded = True

    def load_sql_examples(self, data_dir: str) -> None:
        path = os.path.join(data_dir, "qsql_examples.json")
        defaults = [
            {"question": "查询所有用户信息", "sql": "SELECT * FROM users", "description": "获取用户记录", "database": "sqlite"},
            {"question": "年龄大于30的用户", "sql": "SELECT * FROM users WHERE age > 30", "description": "年龄筛选", "database": "sqlite"},
            {"question": "统计用户总数", "sql": "SELECT COUNT(*) as user_count FROM users", "description": "用户计数", "database": "sqlite"},
            {"question": "查询库存不足的产品", "sql": "SELECT * FROM products WHERE stock < 50", "description": "库存筛选", "database": "sqlite"},
            {"question": "查询用户订单信息", "sql": "SELECT u.name, p.name, o.quantity FROM orders o JOIN users u ON o.user_id = u.id JOIN products p ON o.product_id = p.id", "description": "订单详情", "database": "sqlite"},
            {"question": "按城市统计用户", "sql": "SELECT city, COUNT(*) as count FROM users GROUP BY city", "description": "城市分组", "database": "sqlite"},
        ]
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self.sql_examples = json.load(f)
        else:
            self.sql_examples = defaults
            with open(path, "w", encoding="utf-8") as f:
                json.dump(defaults, f, ensure_ascii=False, indent=2)
            print(f"已生成默认 Q-SQL 示例: {path}")

    def load_table_schemas(self, data_dir: str) -> None:
        path = os.path.join(data_dir, "table_schemas.json")
        defaults = [
            {"table_name": "users", "description": "用户信息表", "columns": [
                {"name": "id", "type": "INTEGER", "description": "用户ID"},
                {"name": "name", "type": "VARCHAR", "description": "用户姓名"},
                {"name": "age", "type": "INTEGER", "description": "用户年龄"},
                {"name": "email", "type": "VARCHAR", "description": "邮箱地址"},
                {"name": "city", "type": "VARCHAR", "description": "所在城市"},
                {"name": "created_at", "type": "DATETIME", "description": "创建时间"},
            ]},
            {"table_name": "products", "description": "产品信息表", "columns": [
                {"name": "id", "type": "INTEGER", "description": "产品ID"},
                {"name": "product_name", "type": "VARCHAR", "description": "产品名称"},
                {"name": "category", "type": "VARCHAR", "description": "产品类别"},
                {"name": "price", "type": "DECIMAL", "description": "产品价格"},
                {"name": "stock", "type": "INTEGER", "description": "库存数量"},
                {"name": "description", "type": "TEXT", "description": "产品描述"},
            ]},
            {"table_name": "orders", "description": "订单信息表", "columns": [
                {"name": "id", "type": "INTEGER", "description": "订单ID"},
                {"name": "user_id", "type": "INTEGER", "description": "用户ID"},
                {"name": "product_id", "type": "INTEGER", "description": "产品ID"},
                {"name": "quantity", "type": "INTEGER", "description": "购买数量"},
                {"name": "total_price", "type": "DECIMAL", "description": "总价格"},
                {"name": "order_date", "type": "DATETIME", "description": "订单日期"},
            ]},
        ]
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self.table_schemas = json.load(f)
        else:
            self.table_schemas = defaults
            with open(path, "w", encoding="utf-8") as f:
                json.dump(defaults, f, ensure_ascii=False, indent=2)
            print(f"已生成默认表结构: {path}")

    def vectorize_and_store(self) -> None:
        self.create_collection()
        all_texts, all_metadata = [], []

        for example in self.sql_examples:
            all_texts.append(f"问题: {example['question']} SQL: {example['sql']} 描述: {example.get('description', '')}")
            all_metadata.append({
                "content_type": "sql_example",
                "question": example["question"],
                "sql": example["sql"],
                "description": example.get("description", ""),
                "table_name": "",
            })

        for schema in self.table_schemas:
            cols = ", ".join(f"{c['name']} ({c['type']}): {c.get('description', '')}" for c in schema["columns"])
            all_texts.append(f"表 {schema['table_name']}: {schema['description']} 字段: {cols}")
            all_metadata.append({
                "content_type": "table_schema",
                "question": "",
                "sql": "",
                "description": schema["description"],
                "table_name": schema["table_name"],
            })

        print(f"--> 向量化 {len(all_texts)} 条知识库文本...")
        embeddings = self.embedding_function.encode_text(all_texts)
        insert_data = [
            [m["content_type"], m["question"], m["sql"], m["description"], m["table_name"], emb.tolist()]
            for m, emb in zip(all_metadata, embeddings)
        ]
        self.collection.insert(insert_data)
        self.collection.flush()
        self.collection.load()
        print(f"知识库写入完成，共 {len(insert_data)} 条")

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.data_loaded:
            self.load_data()
        query_embedding = self.embedding_function.encode_text([query])[0]
        results = self.collection.search(
            [query_embedding.tolist()],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {}},
            limit=top_k,
            output_fields=["content_type", "question", "sql", "description", "table_name"],
        )[0]
        return [{
            "score": float(hit.distance),
            "content_type": hit.entity.get("content_type"),
            "question": hit.entity.get("question"),
            "sql": hit.entity.get("sql"),
            "description": hit.entity.get("description"),
            "table_name": hit.entity.get("table_name"),
        } for hit in results]

    def _fallback_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        results = []
        query_lower = query.lower()
        for example in self.sql_examples:
            question_lower = example["question"].lower()
            sql_lower = example["sql"].lower()
            score = 0
            for word in query_lower.split():
                if word in question_lower:
                    score += 2
                if word in sql_lower:
                    score += 1
            if score > 0:
                results.append({
                    "score": score,
                    "content_type": "sql_example",
                    "question": example["question"],
                    "sql": example["sql"],
                    "description": example.get("description", ""),
                    "table_name": "",
                })
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def add_sql_example(self, question: str, sql: str, description: str = "") -> None:
        new_example = {"question": question, "sql": sql, "description": description, "database": "sqlite"}
        self.sql_examples.append(new_example)
        path = os.path.join(TEXT2SQL_DATA_DIR, "qsql_examples.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.sql_examples, f, ensure_ascii=False, indent=2)
        if self.collection and self.data_loaded:
            emb = self.embedding_function.encode_text([f"问题: {question} SQL: {sql} 描述: {description}"])[0]
            self.collection.insert([["sql_example", question, sql, description, "", emb.tolist()]])
            self.collection.flush()

    def cleanup(self) -> None:
        if self.collection:
            self.collection.release()
        if self.milvus_client and self.milvus_client.has_collection(self.collection_name):
            self.milvus_client.drop_collection(self.collection_name)


def demo() -> None:
    """演示：向量维度检查 + SQLite 查询。"""
    kb = SimpleKnowledgeBase()
    test_vectors = kb.embedding_function.encode_text(["查询用户", "统计数据"])
    print(f"向量维度: {test_vectors.shape}")

    os.makedirs(DB_DIR, exist_ok=True)
    db_path = os.path.join(DB_DIR, "text2sql_demo_v2.db")
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, city TEXT)")
    cursor.executemany("INSERT INTO users VALUES (?, ?, ?, ?)", [
        (1, '张三', 25, '北京'), (2, '李四', 32, '上海'), (3, '王五', 35, '深圳'),
    ])
    conn.commit()

    test_sqls = [
        ("查询所有用户", "SELECT * FROM users"),
        ("年龄大于30的用户", "SELECT * FROM users WHERE age > 30"),
        ("统计用户总数", "SELECT COUNT(*) FROM users"),
    ]
    for i, (question, sql) in enumerate(tqdm(test_sqls, desc="SQL 演示", unit="条"), 1):
        print(f"\n问题 {i}: {question}\n{'-' * 40}\nSQL: {sql}")
        cursor.execute(sql)
        rows = cursor.fetchall()
        if rows:
            print(f"返回 {len(rows)} 行数据")
            for j, row in enumerate(rows[:2], 1):
                print(f"  {j}. {row}")
            if len(rows) > 2:
                print(f"  ... 还有 {len(rows) - 2} 行")
        else:
            print("无数据返回")

    conn.close()
    os.remove(db_path)
    kb.cleanup()


if __name__ == "__main__":
    demo()
