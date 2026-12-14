import os
from dotenv import load_dotenv
load_dotenv(override=True)

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1",
    temperature=0,
)
print("开始调用...")
r = llm.invoke("只回复两个字：通了")
print("返回：", r.content)