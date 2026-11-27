from model_manager import (
    LLM_MODEL_NAME,
    build_openai_client,
    call_with_progress,
    print_device_info,
)

# 0. 设备状态
print_device_info()

# 初始化 OpenAI 兼容客户端（地址与密钥从环境变量读取）
client = build_openai_client()


def send_messages(messages, tools=None):
    """发送消息并获取模型响应（含可能的 tool_calls）。"""
    kwargs = {
        "model": LLM_MODEL_NAME,
        "messages": messages,
        "tool_choice": "auto",  # 让模型自主决定是否调用工具
    }
    if tools is not None:
        kwargs["tools"] = tools
    return client.chat.completions.create(**kwargs).choices[0].message


# 1. 定义工具的 Schema
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定地点的天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "城市和省份，例如：杭州市, 浙江省",
                    }
                },
                "required": ["location"],
            },
        },
    },
]

# 2. 用户提问，模型决策调用工具
messages = [{"role": "user", "content": "杭州今天天气怎么样？"}]
print(f"User> {messages[0]['content']}\n")
message = call_with_progress("模型决策工具调用", send_messages, messages, tools=tools)

# 3. 执行工具，并将结果返回模型
if message.tool_calls:
    print("--- 模型发起了工具调用 ---")
    tool_call = message.tool_calls[0]
    function_info = tool_call.function
    print(f"工具名称: {function_info.name}")
    print(f"工具参数: {function_info.arguments}")

    # 转成 dict 再回灌，避免不同 SDK 版本对 message 对象序列化不一致
    messages.append(message.model_dump(exclude_none=True))

    tool_output = "24℃，晴朗"
    print("--- 执行工具并返回结果 ---")
    print(f"工具执行结果: {tool_output}\n")

    messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": tool_output})

    print("--- 将工具结果返回给模型，获取最终答案 ---")
    final_message = call_with_progress("生成最终回答", send_messages, messages, tools=tools)
    print(f"Model> {final_message.content}")
else:
    print(f"Model> {message.content}")
