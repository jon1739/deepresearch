# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from langgraph.checkpoint.memory import MemorySaver
# StateGraph: LangGraph 的核心类，用于构建状态图。
# START, END: 图的起始和结束节点常量。
from langgraph.graph import END, START, StateGraph

from src.prompts.planner_model import StepType

from .nodes import (
    analyst_node,
    background_investigation_node,
    coder_node,
    coordinator_node,
    human_feedback_node,
    planner_node,
    reporter_node,
    research_team_node,
    researcher_node,
)
from .types import State


def continue_to_running_research_team(state: State):
    """
    Conditional edge function to determine the next step in the research team loop.
    
    [LangGraph 说明]
    这是一个条件边（Conditional Edge）函数。
    它接收当前状态（State）作为输入，并返回下一个要跳转的节点名称（字符串）。
    在 `builder.add_conditional_edges` 中使用。
    """
    current_plan = state.get("current_plan")
    if not current_plan or not current_plan.steps:
        return "planner"

    if all(step.execution_res for step in current_plan.steps):
        return "planner"

    # Find first incomplete step
    incomplete_step = None
    for step in current_plan.steps:
        if not step.execution_res:
            incomplete_step = step
            break

    if not incomplete_step:
        return "planner"

    if incomplete_step.step_type == StepType.RESEARCH:
        return "researcher"
    if incomplete_step.step_type == StepType.ANALYSIS:
        return "analyst"
    if incomplete_step.step_type == StepType.PROCESSING:
        return "coder"
    return "planner"


def _build_base_graph():
    """Build and return the base state graph with all nodes and edges.
    
    [Python 命名约定]
    函数名前的下划线 '_' 表示这是一个内部（私有）函数：
    - 仅供模块内部使用，不应被外部直接调用
    - 不会被 `from module import *` 导入
    - 是一种"约定俗成"的标记，不是语言级别的限制
    
    在本模块中：
    - `_build_base_graph()` 是内部辅助函数，负责具体的图构建逻辑
    - `build_graph()` 和 `build_graph_with_memory()` 是公共 API，供外部调用
    
    [LangGraph 说明]
    构建基础的状态图结构。
    1. 初始化 StateGraph(State)。
    2. 添加节点 (add_node)。
    3. 添加边 (add_edge) 和条件边 (add_conditional_edges)。
    """
    builder = StateGraph(State)
    builder.add_edge(START, "coordinator")
    builder.add_node("coordinator", coordinator_node)
    builder.add_node("background_investigator", background_investigation_node)
    builder.add_node("planner", planner_node)
    builder.add_node("reporter", reporter_node)
    builder.add_node("research_team", research_team_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("analyst", analyst_node)
    builder.add_node("coder", coder_node)
    builder.add_node("human_feedback", human_feedback_node)
    builder.add_edge("background_investigator", "planner")
    
    # add_conditional_edges: 添加条件边
    # 参数 1: 源节点 ("research_team")
    # 参数 2: 路由函数 (continue_to_running_research_team)，根据状态决定下一个节点
    # 参数 3: 可能的目标节点映射 (可选，用于显式声明所有可能的跳转目标)
    builder.add_conditional_edges(
        "research_team",
        continue_to_running_research_team,
        ["planner", "researcher", "analyst", "coder"],
    )
    builder.add_edge("reporter", END)
    return builder


def build_graph_with_memory():
    """Build and return the agent workflow graph with memory.
    
    构建并返回带有内存的代理工作流图。
    """
    # 使用持久内存保存对话历史
    # TODO: 兼容 SQLite / PostgreSQL
    # MemorySaver: LangGraph 提供的简易内存 Checkpointer，用于在内存中保存图的状态历史。
    # 这使得图能够支持"中断/恢复" (Time Travel) 和 Human-in-the-loop 功能。
    memory = MemorySaver()

    # 构建状态图
    builder = _build_base_graph()
    # compile: 将图定义编译为可执行的 Runnable (CompiledGraph)。
    # checkpointer: 传入 checkpointer 以启用持久化和记忆功能。
    return builder.compile(checkpointer=memory)


def build_graph():
    """Build and return the agent workflow graph without memory.
    
    构建并返回不带内存的代理工作流图。
    """
    # 构建状态图
    builder = _build_base_graph()
    # compile: 编译图。如果没有 checkpointer，图将是无状态的（每次运行都是独立的）。
    return builder.compile()


graph = build_graph()
