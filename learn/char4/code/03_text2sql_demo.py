"""Text2SQL 框架演示：知识库检索 → LLM 生成 SQL → 执行与重试。

改造要点：DeepSeek → Qwen；演示数据库落到 output/db；查询循环加 tqdm。
"""

import os
import sqlite3
import sys

from tqdm.auto import tqdm

sys.path.append(os.path.dirname(__file__))

from model_manager import DB_DIR, LLM_MODEL_NAME
from text2sql.text2sql_agent import SimpleText2SQLAgent


def setup_demo():
    """设置演示环境"""
    print("=== Text2SQL 框架演示 ===\n")
    print(f"[LLM] 模型: {LLM_MODEL_NAME}（接口配置从环境变量读取，不回显）")

    print("创建演示数据库...")
    db_path = create_demo_database()

    print("初始化 Text2SQL 代理...")
    agent = SimpleText2SQLAgent()

    print("连接数据库...")
    if not agent.connect_database(db_path):
        print("数据库连接失败!")
        return None

    print("加载知识库...")
    try:
        agent.load_knowledge_base()
        print("知识库加载成功!")
    except Exception as e:
        print(f"知识库加载失败: {e}")
        return None

    return agent, db_path


def create_demo_database() -> str:
    """创建演示数据库（固定落到 output/db）"""
    os.makedirs(DB_DIR, exist_ok=True)
    db_path = os.path.join(DB_DIR, "text2sql_demo.db")
    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""CREATE TABLE users (
        id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE,
        age INTEGER, city TEXT)""")
    cursor.execute("""CREATE TABLE products (
        id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT,
        price REAL, stock INTEGER)""")
    cursor.execute("""CREATE TABLE orders (
        id INTEGER PRIMARY KEY, user_id INTEGER, product_id INTEGER, quantity INTEGER,
        order_date TEXT, total_price REAL,
        FOREIGN KEY (user_id) REFERENCES users(id),
        FOREIGN KEY (product_id) REFERENCES products(id))""")

    cursor.executemany("INSERT INTO users VALUES (?, ?, ?, ?, ?)", [
        (1, '张三', 'zhangsan@email.com', 25, '北京'),
        (2, '李四', 'lisi@email.com', 32, '上海'),
        (3, '王五', 'wangwu@email.com', 28, '广州'),
        (4, '赵六', 'zhaoliu@email.com', 35, '深圳'),
        (5, '陈七', 'chenqi@email.com', 29, '杭州'),
    ])
    cursor.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?)", [
        (1, 'iPhone 15', '电子产品', 7999.0, 50),
        (2, 'MacBook Pro', '电子产品', 12999.0, 20),
        (3, 'Nike运动鞋', '服装', 599.0, 100),
        (4, '办公椅', '家具', 899.0, 30),
        (5, '台灯', '家具', 199.0, 80),
        (6, 'iPad', '电子产品', 3999.0, 40),
        (7, 'Adidas外套', '服装', 399.0, 60),
    ])
    cursor.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", [
        (1, 1, 1, 1, '2024-01-15', 7999.0),
        (2, 2, 3, 2, '2024-01-16', 1198.0),
        (3, 3, 5, 1, '2024-01-17', 199.0),
        (4, 1, 2, 1, '2024-01-18', 12999.0),
        (5, 4, 4, 1, '2024-01-19', 899.0),
        (6, 5, 6, 1, '2024-01-20', 3999.0),
        (7, 2, 7, 1, '2024-01-21', 399.0),
    ])

    conn.commit()
    conn.close()
    print(f"演示数据库已创建: {db_path}")
    return db_path


def run_demo_queries(agent):
    """运行演示查询"""
    demo_questions = [
        "查询所有用户的姓名和邮箱",
        "年龄大于30的用户有哪些",
        "哪些产品的库存少于50",
        "查询来自北京的用户的所有订单",
        "统计每个城市的用户数量",
        "查询价格在500-8000之间的产品",
    ]

    print("\n开始运行演示查询...\n")
    success_count = 0

    for i, question in enumerate(tqdm(demo_questions, desc="Text2SQL 演示查询", unit="条"), 1):
        print(f"\n问题 {i}: {question}")
        print("-" * 60)
        try:
            result = agent.query(question)
            if result["success"]:
                print(f"成功! SQL: {result['sql']}")
                rows_result = result["results"]
                if isinstance(rows_result, dict) and "rows" in rows_result:
                    count = rows_result["count"]
                    print(f"返回 {count} 行数据")
                    for j, row in enumerate(rows_result["rows"][:2], 1):
                        print(f"  {j}. " + " | ".join(f"{k}: {v}" for k, v in row.items()))
                    if count > 2:
                        print(f"  ... 还有 {count - 2} 行")
                else:
                    print(f"结果: {rows_result}")
                success_count += 1
            else:
                print(f"失败: {result['error']}")
                print(f"SQL: {result['sql']}")
        except Exception as e:
            print(f"执行错误: {e}")

    print(f"\n完成: {success_count}/{len(demo_questions)} 条查询成功")


def cleanup(agent, db_path):
    """清理资源"""
    print("\n清理资源...")
    if agent:
        agent.cleanup()
    if os.path.exists(db_path):
        os.remove(db_path)
        print(f"已删除演示数据库: {db_path}")


def main():
    setup_result = setup_demo()
    if setup_result is None:
        return
    agent, db_path = setup_result
    try:
        run_demo_queries(agent)
    finally:
        cleanup(agent, db_path)


if __name__ == "__main__":
    main()
