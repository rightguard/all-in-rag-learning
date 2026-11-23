"""Text2SQL SQL 生成器：Qwen 生成 SQL 与错误修复。"""

import os
from typing import Any, Dict, List


try:
    from langchain_compat import HumanMessage, require
    from model_manager import build_langchain_llm
except ImportError:  # pragma: no cover
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from langchain_compat import HumanMessage, require
    from model_manager import build_langchain_llm


HumanMessage = require(HumanMessage, "HumanMessage", "请安装 langchain-core。")


class SimpleSQLGenerator:
    """简化的 SQL 生成器（模型统一走 .env 的 Qwen 兼容接口）。"""

    def __init__(self, api_key: str = None):
        # api_key 参数保留兼容旧调用；实际配置由 model_manager 从 .env 读取
        self.llm = build_langchain_llm(temperature=0)

    @staticmethod
    def _clean_sql(text: str) -> str:
        text = text.strip()
        if text.startswith("```sql"):
            text = text[6:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        return text.strip()

    def generate_sql(self, user_query: str, knowledge_results: List[Dict[str, Any]]) -> str:
        context = self._build_context(knowledge_results)
        prompt = f"""你是一个SQL专家。请根据以下信息将用户问题转换为SQL查询语句。

数据库信息：
{context}

用户问题：{user_query}

要求：
1. 只返回SQL语句，不要包含任何解释
2. 确保SQL语法正确
3. 使用上下文中提供的表名和字段名
4. 如果需要JOIN，请根据表结构进行合理关联

SQL语句："""
        response = self.llm.invoke([HumanMessage(content=prompt)])
        return self._clean_sql(response.content)

    def fix_sql(
        self, original_sql: str, error_message: str, knowledge_results: List[Dict[str, Any]]
    ) -> str:
        context = self._build_context(knowledge_results)
        prompt = f"""请修复以下SQL语句的错误。

数据库信息：
{context}

原始SQL：
{original_sql}

错误信息：
{error_message}

请返回修复后的SQL语句（只返回SQL，不要解释）："""
        response = self.llm.invoke([HumanMessage(content=prompt)])
        return self._clean_sql(response.content)

    def _build_context(self, knowledge_results: List[Dict[str, Any]]) -> str:
        context = ""
        grouped: Dict[str, List[str]] = {"ddl": [], "qsql": [], "description": []}
        for result in knowledge_results:
            kind = result.get("type")
            if kind in grouped:
                grouped[kind].append(str(result.get("content", "")))

        labels = (
            ("ddl", "=== 表结构信息 ==="),
            ("description", "=== 表和字段描述 ==="),
            ("qsql", "=== 查询示例 ==="),
        )
        for key, label in labels:
            if grouped[key]:
                context += label + "\n" + "\n".join(grouped[key]) + "\n\n"
        return context
