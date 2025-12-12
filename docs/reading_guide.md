# DeerFlow 项目代码阅读指南

本指南将帮助你从零开始理解整个基于 LangGraph 的研究助手项目。

---

## 🎯 阅读路线图

```
第一阶段：核心概念 → 第二阶段：图结构 → 第三阶段：节点实现 → 第四阶段：完整流程
```

---

## 📚 第一阶段：理解核心数据结构（30分钟）

### 1. **State 定义** ⭐⭐⭐⭐⭐
**文件**: `src/graph/types.py`

**为什么从这里开始**：
- State 是整个系统的"血液"，贯穿所有节点
- 理解 State 就理解了系统如何传递信息
- 这是最小最集中的文件

**重点关注**：
```python
class State(TypedDict):
    messages: Annotated[list, add_messages]  # 消息历史
    current_plan: Plan                        # 当前计划
    research_topic: str                       # 研究主题
    observations: list[str]                   # 观察结果
    final_report: str                         # 最终报告
    # ... 其他字段
```

**关键问题**：
- ✅ State 包含哪些字段？
- ✅ 哪些字段是输入，哪些是输出？
- ✅ `Annotated[list, add_messages]` 是什么意思？

**配套阅读**：
- `src/prompts/planner_model.py` - 查看 `Plan` 和 `Step` 的定义

---

## 🏗️ 第二阶段：理解图结构（45分钟）

### 2. **图的构建** ⭐⭐⭐⭐⭐
**文件**: `src/graph/builder.py`

**阅读顺序**：
1. 先看 `_build_base_graph()` 函数
2. 理解节点和边的定义
3. 重点关注条件边 `add_conditional_edges`

**可视化图结构**：
```bash
# 运行这个命令生成 Mermaid 图
python src/workflow.py
```

**关键代码**：
```python
# 1. 添加节点
builder.add_node("coordinator", coordinator_node)
builder.add_node("planner", planner_node)
builder.add_node("researcher", researcher_node)

# 2. 添加固定边
builder.add_edge(START, "coordinator")
builder.add_edge("reporter", END)

# 3. 添加条件边（根据状态动态路由）
builder.add_conditional_edges(
    "research_team",
    continue_to_running_research_team,  # 路由函数
    ["planner", "researcher", "analyst", "coder"]
)
```

**画出流程图**：
```
START 
  ↓
coordinator (澄清需求)
  ↓
[clarification loop?]
  ↓
background_investigator (背景调查)
  ↓
planner (生成计划)
  ↓
human_feedback (人工审核)
  ↓
research_team (协调)
  ↓
[researcher/coder/analyst] (执行步骤)
  ↓
reporter (生成报告)
  ↓
END
```

### 3. **路由逻辑** ⭐⭐⭐⭐
**函数**: `continue_to_running_research_team()`

**作用**: 根据当前计划的步骤类型，决定下一个执行哪个节点

```python
if step.step_type == StepType.RESEARCH:
    return "researcher"  # 跳转到研究员节点
if step.step_type == StepType.PROCESSING:
    return "coder"       # 跳转到编码器节点
if step.step_type == StepType.ANALYSIS:
    return "analyst"     # 跳转到分析师节点
```

---

## 🎭 第三阶段：理解关键节点（2小时）

### 4. **Coordinator 节点** ⭐⭐⭐⭐⭐
**文件**: `src/graph/nodes.py` (第544行开始)
**函数**: `coordinator_node()`

**为什么重要**：
- 这是用户输入的第一个接触点
- 包含复杂的澄清逻辑
- 演示了 `interrupt()` 的使用

**阅读重点**：
1. 澄清功能的实现
2. `bind_tools()` 如何绑定工具
3. `Command` 如何控制流程

**关键代码片段**：
```python
# 绑定工具让 LLM 可以调用
response = (
    get_llm_by_type(AGENT_LLM_MAP["coordinator"])
    .bind_tools([handoff_to_planner])
    .invoke(messages)
)

# 根据工具调用决定下一步
if tool_name == "handoff_to_planner":
    goto = "planner"

return Command(update={...}, goto=goto)
```

### 5. **Planner 节点** ⭐⭐⭐⭐
**文件**: `src/graph/nodes.py` (第262行开始)
**函数**: `planner_node()`

**作用**: 生成结构化的研究计划

**理解要点**：
- 如何调用 LLM 生成 JSON
- 如何解析和验证计划
- `Command` 的两种路由：`human_feedback` 或 `reporter`

### 6. **Human Feedback 节点** ⭐⭐⭐⭐⭐
**文件**: `src/graph/nodes.py` (第443行开始)
**函数**: `human_feedback_node()`

**核心概念**: Human-in-the-loop (HITL)

**关键代码**：
```python
feedback = interrupt("Please Review the Plan.")
# 执行到这里会暂停，等待外部输入
# 当用户提供反馈并 resume 时，这里会返回用户输入

if feedback.startswith("[ACCEPTED]"):
    # 计划被接受，继续执行
elif feedback.startswith("[EDIT_PLAN]"):
    # 需要修改，返回 planner
```

### 7. **Researcher/Coder/Analyst 节点** ⭐⭐⭐⭐
**文件**: `src/graph/nodes.py` (第1234-1344行)

**核心函数**: 
- `researcher_node()` - 网络搜索
- `coder_node()` - 代码执行
- `analyst_node()` - 纯推理分析

**共同点**: 都调用 `_execute_agent_step()`

**关键流程**：
```python
async def _execute_agent_step(state, agent, agent_name):
    # 1. 找到未执行的步骤
    # 2. 准备输入（包含已完成步骤的结果）
    # 3. 调用 agent.ainvoke() 执行
    # 4. 更新步骤的 execution_res
    # 5. 返回 Command 继续循环
```

### 8. **Reporter 节点** ⭐⭐⭐
**文件**: `src/graph/nodes.py` (第881行开始)
**函数**: `reporter_node()`

**作用**: 汇总所有观察结果，生成最终报告

---

## 🔧 第四阶段：辅助模块（1小时）

### 9. **Agent 创建** ⭐⭐⭐⭐
**文件**: `src/agents/agents.py`
**函数**: `create_agent()`

**核心概念**: ReAct Agent

```python
agent = create_react_agent(
    name=agent_name,
    model=get_llm_by_type(llm_type),
    tools=processed_tools,
    prompt=lambda state: apply_prompt_template(...)
)
```

**理解要点**：
- ReAct 模式：Reasoning (思考) + Acting (行动)
- Agent 如何循环调用工具
- `pre_model_hook` 的作用

### 10. **LLM 管理** ⭐⭐⭐
**文件**: `src/llms/llm.py`
**函数**: `get_llm_by_type()`

**作用**: 统一管理不同类型的 LLM

```python
llm = get_llm_by_type("basic")      # 基础模型
llm = get_llm_by_type("reasoning")  # 推理模型
llm = get_llm_by_type("vision")     # 视觉模型
```

### 11. **工具定义** ⭐⭐⭐
**文件**: `src/tools/`

**重点看**：
- `search.py` - 网络搜索工具
- `crawl.py` - 网页爬取工具
- `python_repl.py` - Python 执行工具

---

## 🚀 第五阶段：完整流程（1小时）

### 12. **主入口** ⭐⭐⭐⭐⭐
**文件**: `src/workflow.py`
**函数**: `run_agent_workflow_async()`

**完整流程**：
1. 初始化状态
2. 配置 LangGraph
3. 流式执行 `graph.astream()`
4. 实时显示进度
5. 处理澄清循环
6. 返回最终结果

**实践建议**: 
```bash
# 运行一个简单的查询，观察整个流程
python main.py --query "What is quantum computing?"
```

### 13. **配置系统** ⭐⭐⭐
**文件**: `src/config/configuration.py`

**理解**:
- 如何从 `conf.yaml` 读取配置
- 如何通过 `RunnableConfig` 传递配置
- 配置的优先级（环境变量 > 配置文件 > 默认值）

---

## 🎓 学习检查清单

完成以下任务，确保你真正理解了项目：

### ✅ 基础理解
- [ ] 能画出完整的节点流程图
- [ ] 能解释 State 的每个字段作用
- [ ] 理解 `Command` 和 `interrupt` 的区别
- [ ] 知道条件边如何工作

### ✅ 进阶理解
- [ ] 能解释澄清功能的完整流程
- [ ] 理解 ReAct Agent 的工作原理
- [ ] 知道如何添加新的节点
- [ ] 能修改路由逻辑

### ✅ 高级理解
- [ ] 能添加新的工具
- [ ] 能修改提示词模板
- [ ] 理解 checkpoint 和状态持久化
- [ ] 能集成新的 MCP 服务器

---

## 📖 推荐阅读顺序

### 第1天：核心概念
1. `src/graph/types.py` (15分钟)
2. `src/prompts/planner_model.py` (15分钟)
3. `src/graph/builder.py` (30分钟)
4. 运行 `python src/workflow.py` 看图 (10分钟)

### 第2天：关键节点
5. `src/graph/nodes.py` - `coordinator_node()` (45分钟)
6. `src/graph/nodes.py` - `planner_node()` (30分钟)
7. `src/graph/nodes.py` - `human_feedback_node()` (30分钟)

### 第3天：执行逻辑
8. `src/graph/nodes.py` - `_execute_agent_step()` (45分钟)
9. `src/agents/agents.py` (30分钟)
10. `src/tools/search.py` (15分钟)

### 第4天：完整流程
11. `src/workflow.py` (1小时)
12. `main.py` (30分钟)
13. 实际运行和调试 (1小时)

---

## 🔍 调试技巧

### 1. 启用详细日志
```python
from src.workflow import enable_debug_logging
enable_debug_logging()
```

### 2. 单步调试节点
```python
# 直接测试单个节点
from src.graph.nodes import planner_node
from src.graph.types import State

state = State(messages=[...], research_topic="...")
result = planner_node(state, config)
```

### 3. 可视化图结构
```bash
python src/workflow.py > graph.mmd
# 将输出粘贴到 https://mermaid.live 查看
```

### 4. 查看中间状态
在 `workflow.py` 的循环中添加断点：
```python
async for s in graph.astream(...):
    print(f"Current state keys: {s.keys()}")
    print(f"Messages count: {len(s.get('messages', []))}")
    # 设置断点查看详细内容
```

---

## 🎯 快速参考卡

| 文件 | 核心内容 | 重要性 | 阅读时间 |
|------|---------|--------|---------|
| `types.py` | State 定义 | ⭐⭐⭐⭐⭐ | 15分钟 |
| `builder.py` | 图结构 | ⭐⭐⭐⭐⭐ | 30分钟 |
| `nodes.py` | 所有节点 | ⭐⭐⭐⭐⭐ | 3小时 |
| `workflow.py` | 主入口 | ⭐⭐⭐⭐⭐ | 1小时 |
| `agents.py` | Agent 创建 | ⭐⭐⭐⭐ | 30分钟 |
| `llm.py` | LLM 管理 | ⭐⭐⭐ | 30分钟 |
| `configuration.py` | 配置系统 | ⭐⭐⭐ | 30分钟 |

---

## 💡 实践项目

理解代码后，尝试这些小项目：

### 初级
1. 添加一个新的工具（如天气查询）
2. 修改 Reporter 的输出格式
3. 调整澄清功能的最大轮次

### 中级
4. 添加一个新的节点类型（如 Validator）
5. 实现 PostgreSQL checkpoint
6. 集成一个新的 LLM 提供商

### 高级
7. 添加多语言支持
8. 实现并行执行多个步骤
9. 添加实时协作功能

---

## 📚 扩展阅读

- [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/)
- [LangChain 概念指南](https://python.langchain.com/docs/concepts/)
- [ReAct 论文](https://arxiv.org/abs/2210.03629)
- [本项目的 API 文档](./API.md)

---

**祝你学习愉快！如有疑问，欢迎查看代码注释或提问。** 🚀

