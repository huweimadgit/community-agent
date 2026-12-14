import os
import json
from typing import Annotated, TypedDict

from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

# ========== 1. State：新增 needs_human ==========
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    proposal: dict | None
    needs_human: bool  # 新增:表示是否需要人工确认

# ========== 2. 模型（不变） ==========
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

# ========== 4. 模糊判断：决定要不要人工确认 ==========
def is_ambiguous(message: str, proposal: dict) -> bool:
    # 规则 1：数量不是整数（比如"两份""看着办"）
    quantity = proposal.get("quantity")
    if not isinstance(quantity, int):
        return True
    # 规则 2： 消息出现模糊词
    vague_words = ["看着办", "随便", "留", "差不多", "一些"]
    if any(word in message for word in vague_words):
        return True
    return False

# ========== 5. 解析节点：新增 needs_human 判断 ==========
def parse_node(state: AgentState):
    last_message = state["messages"][-1].content

    prompt = f"""你是一个社区团购的报单解析助手。
从下面的群消息中提取报单信息，只返回一个 JSON 对象， 不要解释， 不要 markdown 代码块。

JSON 格式：
{{"item": "商品名", "quantity": 数字, "action": "add"}}

如果数量无法确定，quantity 填 null。

群消息：
{last_message}
"""  

    raw = llm.invoke(prompt).content
    print("\n--- LLM 原始输出 ---")
    print(raw)

    proposal = parse_json_from_llm(raw)
    print("\n --- 解析后的 proposal ---")
    print(proposal)

    needs_human = is_ambiguous(last_message, proposal)
    print(f"\n --- 是否需要人工确认： {needs_human} ---")

    return {"proposal": proposal, "needs_human": needs_human}

# ========== 6. 条件边：根据 needs_human 决定去哪 ==========
def route_after_parse(state: AgentState) -> str:
    if state["needs_human"]:
        return "human_review"
    return END

# ========== 7. 人工确认节点：用 interrupt 暂停 ==========
def human_review_node(state: AgentState):
    # interrupt 会把 payload 交给外部，并暂停图
    # 外部调用 Command(resume=...) 恢复时，interrupt 的返回值就是外部传入的内容
    decision = interrupt({
        "question": "这条报单需要确认，是否继续？",
        "proposal": state["proposal"],
    })    
    print(f"\n--- 收到人工决策： {decision} ---")
    return {"messages": [AIMessage(content=f"人工确认结果：{decision}")]}

# ========== 8. 建图：新增 human_review 节点和条件边 ==========
builder = StateGraph(AgentState)

builder.add_node("parse", parse_node)
builder.add_node("human_review", human_review_node)
builder.add_edge(START, "parse")
builder.add_conditional_edges(
    "parse",
    route_after_parse,
    {
        "human_review": "human_review",
        END: END,
    }
)
builder.add_edge("human_review", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

# ========== 9. 运行：先跑清晰消息，再跑模糊消息 ==========
if __name__ == "__main__":
    # 场景 A:清晰消息，不会中断
    print("\n========== 场景 A: 信息消息 ==========")
    config_a = {"configurable": {"thread_id": "clear-001"}}
    result_a = graph.invoke(
        {"messages": [HumanMessage(content="草莓两盒")]},
        config_a,
    )
    print("\n=== 场景 A 最终 State ===")
    print("proposal:", result_a["proposal"])
    print("needs_human:", result_a["needs_human"])
    print("messages 数量：", len(result_a["messages"]))

    # 场景 B：模糊消息，会触发 interrupt
    print("\n========== 场景 B：模糊消息 ==========")
    config_b = {"configurable": {"thread_id": "vague-001"}}
    result_b = graph.invoke(
        {"messages": [HumanMessage(content="草莓留两份")]},
        config_b,
    )

    # 检查是否触发了中断
    if "__interrupt__" in result_b:
        print("\n=== 图已暂停，等待人工确认 ===")
        print("中断内容：", result_b["__interrupt__"])

        # 模拟人工确认，恢复执行
        print("\n=== 模拟人工确认：确认，按两份处理 ===")
        result_b2 = graph.invoke(
            Command(resume="确认，按两份处理"),
            config_b,
        )
        print("\n=== 恢复后的最终 State ===")
        print("proposal:", result_b2["proposal"])
        print("messages 数量：", len(result_b2["messages"]))
    else:
        print("\n=== 未触发中断 ===")
        print("proposal:", result_b["proposal"])