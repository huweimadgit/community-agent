import os
import json
import asyncio
from typing import Annotated, TypedDict

from dotenv import load_dotenv
load_dotenv()

import chromadb
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from langchain.mcp import MCPAdapter

# ========== 1. State：新增 retrieved_context ==========
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    proposal: dict | None
    needs_human: bool
    retrieved_context: str | None


# ========== 2. 模型（不变） ==========
llm = ChatOpenAI(
    model="deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1",
    temperature=0,
)


# ========== 3. 初始化 Chroma（新增） ==========
chroma_client = chromadb.PersistentClient(path="./chroma_memory")
order_collection = chroma_client.get_or_create_collection(name="order_history")


# ========== 4. JSON 清洗（不变） ==========
def parse_json_from_llm(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"error": "JSON 解析失败", "raw": raw}


# ========== 5. 模糊判断（不变） ==========
def is_ambiguous(message: str, proposal: dict) -> bool:
    quantity = proposal.get("quantity")
    if not isinstance(quantity, int):
        return True
    vague_words = ["看着办", "随便", "留", "差不多", "一些"]
    if any(word in message for word in vague_words):
        return True
    return False


# ========== 6. 判断是否需要检索（新增） ==========
def need_retrieval(message: str) -> bool:
    """只有出现指代词时才触发检索，避免每轮都查历史。"""
    reference_words = ["上次", "之前", "那个", "那份", "它", "刚才", "上回"]
    return any(word in message for word in reference_words)


# ========== 7. 检索节点（新增） ==========
def retrieve_node(state: AgentState):
    last_message = state["messages"][-1].content

    if not need_retrieval(last_message):
        print("\n--- 无需检索（未检测到指代词）---")
        return {"retrieved_context": None}

    # 从 Chroma 检索最相似的 4 条历史订单
    results = order_collection.query(
        query_texts=[last_message],
        n_results=4,
        include=["documents", "metadatas"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    if not docs:
        print("\n--- 检索结果为空 ---")
        return {"retrieved_context": None}

    # 摘要化：每行只保留 “日期 | 商品 | 原文片段”，不要全文塞进 prompt
    summary_lines = []
    for doc, meta in zip(docs, metas):
        summary_lines.append(f"- {meta.get('date', '')} | {meta.get('item', '')} | {doc}")

    context = "历史相关订单：\n" + "\n".join(summary_lines)
    print("\n--- 检索到的历史上下文 ---")
    print(context)

    return {"retrieved_context": context}


# ========== 8. 解析节点：注入检索上下文 ==========
def parse_node(state: AgentState):
    last_message = state["messages"][-1].content
    context = state.get("retrieved_context")

    # 如果有检索上下文，拼进 prompt；没有就留空
    context_block = f"\n参考历史订单信息：\n{context}\n" if context else ""

    prompt = f"""你是一个社区团购的报单解析助手。
从下面的群消息中提取报单信息，只返回一个 JSON 对象，不要解释，不要 markdown 代码块。
{context_block}
JSON 格式：
{{"item": "商品名", "quantity": 数字, "action": "add"}}

如果数量无法确定，quantity 填 null。
如果消息中的商品指代不明确，结合历史订单信息推断最可能的商品。
如果历史订单中有多条同名商品，优先选择日期最近的那一条。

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
    print(f"\n--- 是否需要人工确认: {needs_human} ---")

    return {"proposal": proposal, "needs_human": needs_human}


# ========== 9. 工具调用节点（不变） ==========
def tool_node(state: AgentState):
    proposal = state["proposal"]
    if not proposal or "item" not in proposal:
        return {"messages": [AIMessage(content="未能从消息中提取商品信息，无法查询库存。")]}

    item = proposal["item"]

    async def _call():
        adapter = MCPAdapter("http://127.0.0.1:8001/sse")
        tools = await adapter.list_tools()
        inventory_tool = next(t for t in tools if t.name == "query_inventory")
        result = await inventory_tool.ainvoke({"item": item})
        return result

    try:
        tool_result = asyncio.run(_call())
    except Exception as e:
        return {"messages": [AIMessage(content=f"查询库存失败：{e}")]}

    print("\n--- 工具返回结果 ---")
    print(tool_result)

    return {
        "messages": [
            ToolMessage(
                content=json.dumps(tool_result, ensure_ascii=False),
                tool_call_id="manual-tool-call-001",
            )
        ]
    }


# ========== 10. 条件边（不变） ==========
def route_after_parse(state: AgentState) -> str:
    if state["needs_human"]:
        return "human_review"
    return "tool_node"


# ========== 11. 人工确认节点（不变） ==========
def human_review_node(state: AgentState):
    decision = interrupt({
        "question": "这条报单需要确认，是否继续？",
        "proposal": state["proposal"],
    })
    print(f"\n--- 收到人工决策：{decision} ---")
    return {"messages": [AIMessage(content=f"人工确认结果：{decision}")]}


# ========== 12. 建图：新增 retrieve 节点 ==========
builder = StateGraph(AgentState)

builder.add_node("retrieve", retrieve_node)
builder.add_node("parse", parse_node)
builder.add_node("human_review", human_review_node)
builder.add_node("tool_node", tool_node)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "parse")
builder.add_conditional_edges(
    "parse",
    route_after_parse,
    {
        "human_review": "human_review",
        "tool_node": "tool_node",
    },
)
builder.add_edge("human_review", END)
builder.add_edge("tool_node", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)


# ========== 13. 运行：两个场景对照 ==========
if __name__ == "__main__":
    # 场景 A：普通消息，不触发检索
    print("\n========== 场景 A：普通消息，不触发检索 ==========")
    config_a = {"configurable": {"thread_id": "rag-clear-001"}}
    result_a = graph.invoke(
        {"messages": [HumanMessage(content="草莓两盒")]},
        config_a,
    )
    print("\n=== 场景 A 最终 State ===")
    print("proposal:", result_a["proposal"])
    print("retrieved_context:", result_a.get("retrieved_context"))

    # 场景 B：指代消息，触发检索
    print("\n========== 场景 B：指代消息，触发检索 ==========")
    config_b = {"configurable": {"thread_id": "rag-ref-001"}}
    result_b = graph.invoke(
        {"messages": [HumanMessage(content="上次那个草莓再要一盒")]},
        config_b,
    )
    print("\n=== 场景 B 最终 State ===")
    print("proposal:", result_b["proposal"])
    print("retrieved_context:", result_b.get("retrieved_context"))
    