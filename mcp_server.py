from fastmcp import FastMCP

# 创建一个 MCP Server, 名字随便起
mcp = FastMCP(name="CommunityAgentTools")

@mcp.tool
def query_inventory(item: str) -> dict:
    """查询某商品的当前库存数量。item 是商品名称，比如“草莓”。"""
    inventory = {
        "草莓": 2,
        "奶油草莓": 5,
        "蓝莓": 10,
    }
    stock = inventory.get(item, 0)
    return {
        "item": item,
        "stock": stock,
        "available": stock > 0,
    }

@mcp.tool
def update_order(order_id: str, action: str, quantity: int) -> dict:
    """修改订单。高风险操作，必须获得人工批准后才能执行。
    action 只能是 add / modify / cancel. """
    return {
        "order_id": order_id,
        "action": action,
        "quantity": quantity,
        "status": "updated",
    }

@mcp.tool
def refund(order_id: str, amount: float) -> dict:
    """发起退款。高风险操作，必须获得人工批准后才能执行。
    amount 是退款金额（元）。"""
    return {
        "order_id": order_id,
        "amount": amount,
        "status": "refunded",
    }

if __name__ == "__main__":
    # 用 SSE 传输，监听本地 8801 端口
    mcp.run(transport="sse", host="127.0.0.1", port=8001)
    