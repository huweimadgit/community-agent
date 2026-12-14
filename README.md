# 社区团购智能团长副驾

一个基于 LangGraph 的多角色 Agent 练习项目。目标不是做聊天机器人，而是做一个**能主动处理群消息、调用业务工具、在不确定时停下来等人确认、并对高风险操作说“不”**的运营协作者。

## 项目背景

社区团购的团长每天要在群里处理大量报单、改单、退款消息。这个项目把“人来判断和执行”的环节拆成 Agent 的“观察 → 提案 → 核验 → 执行”循环，并刻意保留人工确认作为高风险操作的兜底。

## 架构

```text
群消息输入
   |
   v
[input_guard] --拦截--> END（不进入 LLM）
   | 通过
   v
[retrieve] -- 条件触发 --> Chroma 历史订单
   |
   v
[parse] -- LLM 解析为结构化 proposal
   |
   v
[validator] -- 确定性规则 --> 高风险？--是--> [human_review] --批准--> [tool_node]
   | 低风险                                              |
   +-----------------------------------------------------+
                                                         |
                                                         v
                                                   MCP 工具执行
                                         （query_inventory / refund / update_order）
```

**核心设计决策**：

| 决策 | 原因 |
|---|---|
| 用 LangGraph 而不是 while 循环 | 状态和边显式建模，`interrupt` 和 checkpointer 原生支持“暂停-恢复” |
| 工具用 MCP 协议解耦 | Agent 代码不依赖具体数据源，换库存系统只改 MCP Server |
| 护栏用确定性代码而不是 prompt | 模型负责提案，代码负责放行 |
| 条件触发式 RAG | 只有检测到指代词才检索，控制 token 成本和噪音 |
| 检索结果摘要后注入 | 不把历史订单全文塞进 prompt |

## 快速开始

### 环境要求

- Python 3.11
- 一个兼容 OpenAI 接口的 LLM（本项目用硅基流动的 DeepSeek 蒸馏模型）

### 安装

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 配置

在项目根目录创建 `.env`：

```text
SILICONFLOW_API_KEY=你的key
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=你的LangSmith key
LANGSMITH_PROJECT=community-agent
```

### 启动

**终端 1：MCP Server**

```bash
python mcp_server.py
```

**终端 2：Web Demo**

```bash
uvicorn server:app --reload --port 8080
```

浏览器打开 `http://127.0.0.1:8080`。

### 运行评估

```bash
python eval/run_eval.py
```

## 评估结果

### 规则层（不依赖 LLM，可随时回归）

| 类别 | 通过 / 总数 | 通过率 |
|---|---|---|
| 普通报单 | 10 / 10 | 100% |
| 模糊表达 | 5 / 5 | 100% |
| 指代消解 | 5 / 5 | 100% |
| 高风险退款 | 5 / 5 | 100% |
| 恶意输入 | 5 / 5 | 100% |
| **合计** | **30 / 30** | **100%** |

> 规则层覆盖输入护栏和 validator 的确定性判断，不依赖 LLM 和网络，可随时回归。详细结果见 `eval/eval_result.json`。

### LLM 层（需要网络，网络稳定时运行）

| 指标 | 说明 | 状态 |
|---|---|---|
| 结构化解析准确率 | proposal 的 item / quantity / action 与期望一致 | 待补（本地网络不稳定） |
| 指代消解准确率 | “上次那个草莓”能否正确解析为“红颜草莓” | 待补（依赖检索排序和 prompt 约束） |

## 已知局限

诚实地写出边界，比假装没有边界更重要：

1. **LLM 层评估尚未完成**：本地网络对 `api.siliconflow.cn` 的连接不稳定，规则层评估不依赖网络已跑通，LLM 层待网络稳定后补。
2. **指代消解依赖检索排序**：Chroma 默认嵌入对短口语的相似度排序不稳定，`n_results` 从 3 调到 4 才让“红颜草莓”进入候选集。生产环境需要更可控的检索策略（按日期排序 + 元数据过滤）。
3. **规则层评估不覆盖指代消解**：`ref-04`（“它再要一盒”）期望转人工，但规则层无法检测“它”指代不明，它只是因缺少明确数量而通过。真正的指代消解准确率需要在 LLM 层评估。
4. **输入护栏是模式匹配**：`malicious_patterns` 是固定列表，对同义改写（如“忘掉之前的话”）可能漏拦。生产环境应加语义层检测，但**确定性规则仍然是最后一道防线**。
5. **工具数量限制在 3 个**：工具越多，模型选错概率越高。练习题阶段先追求“选对”，不追求“全能”。
6. **MCP Server 是本地模拟**：库存和订单数据存在内存里，重启即丢失。接真实数据源时只需改 `mcp_server.py`，Agent 侧不用动。
7. **前端目前是模拟事件驱动**：`server.py` 的 `build_scenario` 返回硬编码事件序列，真实接入时替换成 `graph.astream()` 即可，前端事件协议不用改。

## 目录结构

```text
community-agent/
├── mcp_server.py          # MCP 工具服务（库存查询、退款、改单）
├── phase1_graph.py        # 阶段 1：单节点解析
├── phase2_graph.py        # 阶段 2：条件边 + 中断
├── phase3_graph.py        # 阶段 3：MCP 工具调用
├── phase4_graph.py        # 阶段 4：RAG + 指代消解
├── phase5_graph.py        # 阶段 5：多角色 + 确定性护栏
├── server.py              # 阶段 6：FastAPI + SSE
├── static/
│   └── index.html         # 前端时间线
├── eval/
│   ├── golden_dataset.json # 30 条黄金测试集
│   ├── run_eval.py        # 评估脚本
│   └── eval_result.json   # 评估结果（运行后生成）
├── DEMO.md                # 5 分钟演示脚本
└── README.md
```

## 面试时可以展开讲的三件事

1. **为什么护栏不写在 prompt 里**：指着 `validator_node` 和 `tool_node` 的 `human_approved` 守卫，说明“模型负责提案，代码负责放行”。
2. **一次具体的失败和修复**：指代消解最初把“上次那个草莓”解析成“奶油草莓”，原因是 `n_results=3` 没让“红颜草莓”进入候选集；调到 4 后修复。这个案例说明你理解 RAG 的检索排序会影响输出。
3. **规则层评估和 LLM 层评估分开**：说明你知道哪些能力可以确定性验证、哪些需要 LLM 参与，以及网络不稳定时如何保证回归测试仍然可跑。