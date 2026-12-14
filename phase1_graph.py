import os
import json
from typing import Annotated, TypedDict

from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# ========== 1. 定义 State ==========
class AgentState(TypedDict):
    # messages 用 add_messages 作为 reducer: 新消息追加，不覆盖历史
    messages: Annotated[list, add_messages]
    # proposal 存解析出来的结构化提案
    proposal: dict | None

# ========== 2. 初始化模型 ==========
# 继续用昨天跑通的硅基流动
llm = ChatOpenAI(
    model="deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1",
    temperature=0,
)

# ========== 3. 写一个 JSON 清洗函数 ==========
# 模型有时会用 ```json  包裹，或者前后多说一句话
# 这个函数负责把 JSON 主体抠出来，解析失败时保留原始输出方便排查
def parse_json_from_llm(raw: str) -> dict:
    text = raw.strip()

    # 去掉 markdown 代码块围栏
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    # 只取第一个 { 到最后一个 } 之间的内容
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {
            "error": "JSON 解析失败",
            "raw": raw,
        }
    
# ========== 4. 定义解析节点 ==========
def parse_node(state: AgentState):
    last_message = state["messages"][-1].content

    prompt = f"""你是一个社区团购的报单解析助手。
从下面的群消息中提取报单信息，只返回一个 JSON 对象，不要解释，不要 markdown 代码块。

JSON 格式：
{{"item": "商品名", "quantity": 数字, "action": "add" }}

群消息：
{last_message}
"""

    raw = llm.invoke(prompt).content
    print("\n--- LLM 原始输出 ---")
    print(raw)

    proposal = parse_json_from_llm(raw)
    print("\n--- 解析后的 proposal ---")
    print(proposal)

    # 节点只返回重要更新的字段，LangGraph 会合并进 State
    return {"proposal": proposal}

# ========== 5. 建图并编译 ==========
builder = StateGraph(AgentState)

builder.add_node("parse", parse_node)
builder.add_edge(START, "parse")
builder.add_edge("parse", END)

graph = builder.compile()

# ========== 6. 运行 ==========
if __name__ == "__main__":
    user_message = "草莓两盒"

    print("=== 输入消息 ===")
    print(user_message)

    result = graph.invoke({
        "messages": [HumanMessage(content=user_message)]
    })

    print("\n=== 最终 State ===")
    print("proposal:", result["proposal"])
    print("messages 数量:", len(result["messages"]))
