import os
from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
print(os.getenv("SILICONFLOW_API_KEY"))
llm = ChatOpenAI(
    model="deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1",
    temperature=0
)
result = llm.invoke("用一句话解释什么是Agent")
print(result.content)