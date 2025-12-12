# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

# ============================================================
# 标准库导入
# ============================================================
import logging  # Python 标准日志库，用于记录运行时信息、错误和调试信息

# ============================================================
# 项目内部导入
# ============================================================

# 配置管理模块
from src.config.configuration import get_recursion_limit
# get_recursion_limit: 获取 LangGraph 图执行的最大递归深度限制
# 防止图在循环或复杂流程中无限递归，避免栈溢出

# 图构建模块
from src.graph import build_graph
# build_graph: 核心函数，构建整个 LangGraph 工作流图
# 返回一个编译好的 CompiledGraph 对象，包含所有节点和边的定义
# 这是整个系统的"大脑"，定义了从用户输入到最终报告的完整流程

# 图工具函数
from src.graph.utils import build_clarified_topic_from_history
# build_clarified_topic_from_history: 从澄清历史中构建完整的澄清主题
# 用于澄清功能，将多轮对话合并成一个完整的研究主题描述

# 配置日志
logging.basicConfig(
    level=logging.INFO,  # 默认级别是 INFO
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


def enable_debug_logging():
    """启用调试级别的日志记录以获取更详细的执行信息。"""
    logging.getLogger("src").setLevel(logging.DEBUG)


logger = logging.getLogger(__name__)

# 创建图实例
# 这是整个工作流的核心，通过 build_graph() 构建 LangGraph 状态图
graph = build_graph()


async def run_agent_workflow_async(
    user_input: str,
    debug: bool = False,
    max_plan_iterations: int = 1,
    max_step_num: int = 3,
    enable_background_investigation: bool = True,
    enable_clarification: bool | None = None,
    max_clarification_rounds: int | None = None,
    initial_state: dict | None = None,
):
    """使用给定的用户输入异步运行代理工作流。
    
    这是整个 DeerFlow 系统的主入口函数，负责：
    1. 初始化状态和配置
    2. 运行 LangGraph 工作流
    3. 处理澄清流程（如果启用）
    4. 返回最终结果

    Args:
        user_input: 用户的查询或请求
        debug: 如果为 True，启用调试级别日志记录
        max_plan_iterations: 最大计划迭代次数
        max_step_num: 计划中的最大步骤数
        enable_background_investigation: 如果为 True，在规划前执行网络搜索以增强上下文
        enable_clarification: 如果为 None，使用 State 类的默认值 (False)；如果为 True/False，则覆盖
        max_clarification_rounds: 允许的最大澄清轮次
        initial_state: 要使用的初始状态（用于澄清期间的递归调用）

    Returns:
        工作流完成后的最终状态
    """
    if not user_input:
        raise ValueError("Input could not be empty")

    if debug:
        enable_debug_logging()

    logger.info(f"Starting async workflow with user input: {user_input}")

    # 使用提供的 initial_state 或创建新的
    if initial_state is None:
        initial_state = {
            # 运行时变量
            "messages": [{"role": "user", "content": user_input}],
            "auto_accepted_plan": True,
            "enable_background_investigation": enable_background_investigation,
        }
        initial_state["research_topic"] = user_input
        initial_state["clarified_research_topic"] = user_input

        # 仅在显式提供时设置澄清参数
        # 如果为 None，将使用 State 类默认值 (enable_clarification=False)
        if enable_clarification is not None:
            initial_state["enable_clarification"] = enable_clarification

        if max_clarification_rounds is not None:
            initial_state["max_clarification_rounds"] = max_clarification_rounds

    # 配置 LangGraph 运行参数
    config = {
        "configurable": {
            "thread_id": "default",
            "max_plan_iterations": max_plan_iterations,
            "max_step_num": max_step_num,
            # MCP (Model Context Protocol) 服务器配置
            "mcp_settings": {
                "servers": {
                    "mcp-github-trending": {
                        "transport": "stdio",
                        "command": "uvx",
                        "args": ["mcp-github-trending"],
                        "enabled_tools": ["get_github_trending_repositories"],
                        "add_to_agents": ["researcher"],
                    }
                }
            },
        },
        "recursion_limit": get_recursion_limit(default=100),
    }
    last_message_cnt = 0  # 跟踪已处理的消息数量，避免重复显示
    final_state = None    # 保存最终状态，用于后续判断是否需要澄清
    
    # ============================================================
    # 异步流式执行 LangGraph 工作流
    # ============================================================
    # graph.astream: LangGraph 的异步流式执行方法
    # - 非阻塞执行，逐步返回中间状态
    # - 相比 invoke()，可以实时看到执行进度
    # - 每个节点执行完成后都会产生一个状态更新
    #
    # stream_mode="values": 流式返回完整的状态值（而非增量更新）
    # - "values": 返回完整状态字典（包含所有字段）
    # - "updates": 仅返回状态变化部分
    # - "messages": 仅返回消息列表
    async for s in graph.astream(
        input=initial_state, config=config, stream_mode="values"
    ):
        try:
            # 保存当前状态为最终状态（循环结束后使用）
            final_state = s
            
            # ============================================================
            # 处理包含消息的状态更新
            # ============================================================
            if isinstance(s, dict) and "messages" in s:
                # 防止重复显示：只处理新增的消息
                if len(s["messages"]) <= last_message_cnt:
                    continue  # 消息数量没有增加，跳过
                
                # 更新已处理的消息计数
                last_message_cnt = len(s["messages"])
                
                # 获取最新的一条消息（列表最后一个元素）
                message = s["messages"][-1]
                
                # ============================================================
                # 根据消息类型选择显示方式
                # ============================================================
                if isinstance(message, tuple):
                    # 元组类型消息：直接打印
                    # 通常是中断消息或特殊格式的状态信息
                    # 格式：(sender, content)
                    print(message)
                else:
                    # LangChain 消息对象：使用 pretty_print() 方法
                    # 支持的类型：AIMessage, HumanMessage, ToolMessage 等
                    # pretty_print() 会格式化输出消息类型、发送者和内容
                    message.pretty_print()
            else:
                # ============================================================
                # 处理其他类型的状态更新
                # ============================================================
                # 例如：仅包含元数据的状态、错误信息等
                print(f"Output: {s}")
                
        except Exception as e:
            # 捕获并记录流处理过程中的任何错误
            # 不中断整个工作流，继续处理后续状态
            logger.error(f"Error processing stream output: {e}")
            print(f"Error processing output: {str(e)}")

    # 使用集中逻辑检查是否需要澄清
    if final_state and isinstance(final_state, dict):
        # 动态导入 needs_clarification 函数（避免循环导入）
        # needs_clarification: 判断是否需要继续澄清流程的核心函数
        # 检查条件：enable_clarification=True、未完成、未超过最大轮次
        from src.graph.nodes import needs_clarification

        if needs_clarification(final_state):
            # 等待用户输入
            print()
            clarification_rounds = final_state.get("clarification_rounds", 0)
            max_clarification_rounds = final_state.get("max_clarification_rounds", 3)
            user_response = input(
                f"Your response ({clarification_rounds}/{max_clarification_rounds}): "
            ).strip()

            if not user_response:
                logger.warning("Empty response, ending clarification")
                return final_state

            # 使用用户响应继续工作流
            current_state = final_state.copy()
            current_state["messages"] = final_state["messages"] + [
                {"role": "user", "content": user_response}
            ]
            # 保留澄清相关的状态字段
            for key in (
                "clarification_history",
                "clarification_rounds",
                "clarified_research_topic",
                "research_topic",
                "locale",
                "enable_clarification",
                "max_clarification_rounds",
            ):
                if key in final_state:
                    current_state[key] = final_state[key]

            # 递归调用自身以继续澄清流程
            return await run_agent_workflow_async(
                user_input=user_response,
                max_plan_iterations=max_plan_iterations,
                max_step_num=max_step_num,
                enable_background_investigation=enable_background_investigation,
                enable_clarification=enable_clarification,
                max_clarification_rounds=max_clarification_rounds,
                initial_state=current_state,
            )

    logger.info("Async workflow completed successfully")


if __name__ == "__main__":
    # 当直接运行此文件时，打印 LangGraph 的 Mermaid 图表
    # xray=True: 显示详细的内部节点结构
    # draw_mermaid(): 生成 Mermaid 格式的流程图代码，可在 Mermaid 编辑器中可视化
    print(graph.get_graph(xray=True).draw_mermaid())
