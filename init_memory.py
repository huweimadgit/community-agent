import chromadb
from chromadb.config import Settings

# 持久化存储到 ./chroma_memory 文件夹，脚本退出后数据不丢
client = chromadb.PersistentClient(path="./chroma_memory")

# 获取或创建集合（相当于“表”）
collection = client.get_or_create_collection(name="order_history")

# 模拟历史订单：注意这里故意放两种草莓，用来验证指代消除是否准确
documents = [
    "2026-11-01 客户订购了 红颜草莓 2盒，单价35元",
    "2026-11-03 客户订购了 奶油草莓 1盒，单价28元",
    "2026-11-05 客户订购了 蓝莓 3盒，单价45元",
    "2026-11-07 客户订购了 红颜草莓 1盒，单价35元",
]

metadatas = [
    {"item": "红颜草莓", "date": "2026-11-01"},
    {"item": "奶油草莓", "date": "2026-11-03"},
    {"item": "蓝莓", "date": "2026-11-05"},
    {"item": "红颜草莓", "date": "2026-11-07"},
]

ids = ["order-001", "order-002", "order-003", "order-004"]

# 先清空旧数据（避免重复运行累计重复数据）
try: 
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing['ids'])
except Exception:
    pass

collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids,
)

print("已写入历史订单：", collection.count(), "条")