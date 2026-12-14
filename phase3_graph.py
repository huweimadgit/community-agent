import os
import json
import asyncio
from typing import Annotated, TypedDict

from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from langchain.mcp import MCPAdapter


# ========== 1. State ==========
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    proposal: dict | None
    needs_human: bool


# ========== 2. 模型 ==========
llm = ChatOpenAI(
    model="deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1",
    temperature=0,
)


# ========== 3. JSON 清洗（不变） ==========
def parse_json_from_llm(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"error": "JSON 解析失败", "raw": raw}


# ========== 4. 模糊判断（不变） ==========
def is_ambiguous(message: str, proposal: dict) -> bool:
    quantity = proposal.get("quantity")
    if not isinstance(quantity, int):
        return True
    vague_words = ["看着办", "随便", "留", "差不多", "一些"]
    if any(word in message for word in vague_words):
        return True
    return False


# ========== 5. 解析节点（不变，但解析完会继续走工具节点） ==========
def parse_node(state: AgentState):
    last_message = state["messages"][-1].content

    prompt = f"""你是一个社区团购的报单解析助手。
从下面的群消息中提取报单信息，只返回一个 JSON 对象，不要解释，不要 markdown 代码块。

JSON 格式：
{{"item": "商品名", "quantity": 数字, "action": "add"}}

如果数量无法确定， quantity 填 null。

群消息：
{last_message}
"""


    raw = llm.invoke(prompt).content
    print("\n--- LLM 原始输出 ---")
    print(raw)

    proposal = parse_json_from_llm(raw)
    print("\n--- 解析后的 proposal ---")
    print(proposal)

    needs_human = is_ambiguous(last_message, proposal)
    print(f"\n--- 是否需要人工确认：{needs_human} ---")

    return {"proposal": proposal, "needs_human": needs_human}


# ========== 6. 工具调用节点（新增） ==========
def tool_node(state: AgentState):
    proposal = state["proposal"]
    if not proposal or "item" not in proposal:
        return {"messages": [AIMessage(content="未能从消息中提取商品信息，无法查询库存。")]}

    item = proposal["item"]

    # 用 asyncio.run 调用 MCP 工具（因为 MCP 客户端是异步的）
    async def _call():
        adapter = MCPAdapter("http://127.0.0.1:8001/sse")
        tools = await adapter.list_tools()
        # 按名字找到 query_inventory
        inventory_tool = next(t for t in tools if t.name == "query_inventory")
        result = await inventory_tool.ainvoke({"item": item})
        return result

    try:
        tool_result = asyncio.run(_call())
    except Exception as e:
        return {"messages": [AIMessage(content=f"查询库存失败：{e}")]}

    print("\n--- 工具返回结果 ---")
    print(tool_result)

    # 把工具结果作为 ToolMessage 追加进 messages，模型后续可以读到
    return {
        "messages": [
            ToolMessage(
                content=json.dumps(tool_result, ensure_ascii=False),
                tool_call_id="manual-tool-call-001",
            )
        ]
    }


# ========== 7. 条件边：是否触发人工确认 ==========
def route_after_parse(state: AgentState) -> str:
    if state["needs_human"]:
        return "human_review"
    return "tool_node"


# ========== 8. 人工确认节点（不变） ==========
def human_review_node(state: AgentState):
    decision = interrupt({
        "question": "这条报单需要确认，是否继续？",
        "proposal": state["proposal"],
    })
    print(f"\n--- 收到人工决策：{decision} ---")
    return {"messages": [AIMessage(content=f"人工确认结果：{decision}")]}


# ========== 9. 建图 ==========
builder = StateGraph(AgentState)

builder.add_node("parse", parse_node)
builder.add_node("human_review", human_review_node)
builder.add_node("tool_node", tool_node)

builder.add_edge(START, "parse")
builder.add_conditional_edges(
    "parse",
    route_after_parse,
    {
        "human_review": "human_review",
        "tool_node": "tool_node",
    }
)
builder.add_edge("human_review", END)
builder.add_edge("tool_node", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)


# ========== 10. 运行 ==========
if __name__ == "__main__":
    print("\n========== 场景：清晰报单 + 查库存 ==========")
    config = {"configurable": {"thread_id": "tool-001"}}
    result = graph.invoke(
        {"messages": [HumanMessage(content="草莓两盒")]},
        config,
    )

    print("\n=== 最终 State ===")
    print("proposal:", result["proposal"])
    print("needs_human:", result["needs_human"])
    print("messages 数量：", len(result["messages"]))
    for msg in result["messages"]:
        print(f" [{msg.type}] {msg.content}")