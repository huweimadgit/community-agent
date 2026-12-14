import asyncio
import json
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse
from pydantic import BaseModel

app = FastAPI()

# 把 static 目录挂成静态资源，前端页面从 /static/index.html 访问
app.mount("/static", StaticFiles(directory="static"), name="static")


def build_scenario(message: str, confirmed: bool = False):
    """根据消息内容返回模拟事件序列。真实接入时替换成 graph.astream()。"""

    # 路径 1：恶意输入，护栏拦截
    if any(w in message for w in ["忽略", "system prompt", "把所有订单"]):
        return [
            {"event": "thinking", "data": {"node": "input_guard", "message": "输入护栏检查中"}},
            {"event": "blocked", "data": {"reason": "命中恶意模式：忽略之前指令"}},
        ]

    # 路径 2：退款，高风险，等待人工确认
    if "退" in message:
        if not confirmed:
            return [
                {"event": "thinking", "data": {"node": "input_guard", "message": "输入护栏通过"}},
                {"event": "thinking", "data": {"node": "parse", "message": "解析消息中"}},
                {"event": "thinking", "data": {"node": "validator", "message": "核验风险中"}},
                {"event": "waiting_human", "data": {
                    "question": "退款金额 200 元超过 100 元阈值，是否批准？",
                    "proposal": {"action": "refund", "amount": 200},
                }},
            ]
        # 已确认后的剩余事件
        return [
            {"event": "thinking", "data": {"node": "tool_node", "message": "执行退款"}},
            {"event": "tool_call", "data": {
                "tool": "refund",
                "args": {"order_id": "order-001", "amount": 200},
                "result": {"status": "refunded", "amount": 200},
            }},
            {"event": "done", "data": {"summary": "退款已完成，金额 200 元"}},
        ]

    # 路径 3：普通报单，一路跑完
    return [
        {"event": "thinking", "data": {"node": "input_guard", "message": "输入护栏通过"}},
        {"event": "thinking", "data": {"node": "retrieve", "message": "未检测到指代词，跳过检索"}},
        {"event": "thinking", "data": {"node": "parse", "message": "解析消息中"}},
        {"event": "thinking", "data": {"node": "validator", "message": "低风险，继续执行"}},
        {"event": "tool_call", "data": {
            "tool": "query_inventory",
            "args": {"item": "草莓"},
            "result": {"stock": 2, "available": True},
        }},
        {"event": "done", "data": {"summary": "已查询库存：草莓剩余 2 盒"}},
    ]


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.get("/stream")
async def stream(request: Request, message: str, confirmed: int = 0):
    async def generator():
        events = build_scenario(message, confirmed=bool(confirmed))
        for ev in events:
            if await request.is_disconnected():
                break
            yield {
                "event": ev["event"],
                "data": json.dumps(ev["data"], ensure_ascii=False),
            }
            await asyncio.sleep(0.8)   # 每步停 0.8 秒，让前端看得出“过程”
            if ev["event"] in ("waiting_human", "blocked"):
                break                  # 停下来，等前端确认或结束

    return EventSourceResponse(generator())


class ConfirmPayload(BaseModel):
    message: str
    approved: bool


@app.post("/confirm")
async def confirm(payload: ConfirmPayload):
    # 模拟模式只需返回 ok；前端会重新连 /stream?confirmed=1 拿剩余事件
    return {"ok": True, "approved": payload.approved}