from typing import List

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from tqdm.auto import tqdm

from model_manager import build_langchain_llm, call_with_progress, print_device_info

# 0. 设备状态（本章为纯 LLM 调用，GPU 状态用于环境可见性）
print_device_info()

# 1. 定义数据结构
class PersonInfo(BaseModel):
    name: str = Field(description="人物姓名")
    age: int = Field(description="人物年龄")
    skills: List[str] = Field(description="技能列表")


# 2. 创建解析器
parser = PydanticOutputParser(pydantic_object=PersonInfo)

# 3. 创建提示模板
prompt = PromptTemplate(
    template="请根据以下文本提取信息。\n{format_instructions}\n{text}\n",
    input_variables=["text"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

# 4. 初始化 LLM 并创建处理链
llm = build_langchain_llm()
chain = prompt | llm | parser

# 5. 执行调用链
text = "张三今年30岁，他擅长Python和Go语言。"
result = call_with_progress("结构化提取", chain.invoke, {"text": text})

# 6. 打印结果
print("\n--- 解析结果 ---")
print(f"结果类型: {type(result)}")
print(result)
print("--------------------\n")

print(f"姓名: {result.name}")
print(f"年龄: {result.age}")
print(f"技能: {result.skills}")
