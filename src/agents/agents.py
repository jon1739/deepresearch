# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

import logging
from typing import List, Optional

# create_react_agent: LangGraph 预构建的工厂函数，用于创建一个实现 ReAct 模式的 Agent。
# ReAct (Reasoning + Acting) 是一种让 LLM 交替进行思考和行动（调用工具）的范式。
# 这个函数返回一个 CompiledGraph，它可以直接作为节点添加到 LangGraph 中。
from langgraph.prebuilt import create_react_agent

from src.agents.tool_interceptor import wrap_tools_with_interceptor
from src.config.agents import AGENT_LLM_MAP
from src.llms.llm import get_llm_by_type
from src.prompts import apply_prompt_template

logger = logging.getLogger(__name__)


# 使用配置的 LLM 类型创建代理
def create_agent(
    agent_name: str,
    agent_type: str,
    tools: list,
    prompt_template: str,
    pre_model_hook: callable = None,
    interrupt_before_tools: Optional[List[str]] = None,
):
    """Factory function to create agents with consistent configuration.
    
    工厂函数，使用一致的配置创建代理。

    Args:
        agent_name: 代理名称
        agent_type: 代理类型 (researcher, coder等)
        tools: 代理可用的工具列表
        prompt_template: 要使用的提示词模板名称
        pre_model_hook: 可选的钩子函数，在模型调用前预处理状态
        interrupt_before_tools: 可选的工具名称列表，在执行前中断

    Returns:
        已配置的代理图
    """
    logger.debug(
        f"Creating agent '{agent_name}' of type '{agent_type}' "
        f"with {len(tools)} tools and template '{prompt_template}'"
    )
    
    # 如果指定，用中断逻辑包装工具
    processed_tools = tools
    if interrupt_before_tools:
        logger.info(
            f"Creating agent '{agent_name}' with tool-specific interrupts: {interrupt_before_tools}"
        )
        logger.debug(f"Wrapping {len(tools)} tools for agent '{agent_name}'")
        processed_tools = wrap_tools_with_interceptor(tools, interrupt_before_tools)
        logger.debug(f"Agent '{agent_name}' tool wrapping completed")
    else:
        logger.debug(f"Agent '{agent_name}' has no interrupt-before-tools configured")

    if agent_type not in AGENT_LLM_MAP:
        logger.warning(
            f"Agent type '{agent_type}' not found in AGENT_LLM_MAP. "
            f"Falling back to default LLM type 'basic' for agent '{agent_name}'. "
            "This may indicate a configuration issue."
        )
    llm_type = AGENT_LLM_MAP.get(agent_type, "basic")
    logger.debug(f"Agent '{agent_name}' using LLM type: {llm_type}")
    
    logger.debug(f"Creating ReAct agent '{agent_name}'")
    # create_react_agent:
    # 1. model: 使用的 LLM 模型对象（LangChain BaseChatModel）。
    # 2. tools: Agent 可用的工具列表。
    # 3. prompt: 系统提示词。可以是字符串或返回消息列表的函数。
    #    这里使用 lambda 根据当前 state 动态生成提示词。
    agent = create_react_agent(
        name=agent_name,
        model=get_llm_by_type(llm_type),
        tools=processed_tools,
        prompt=lambda state: apply_prompt_template(
            prompt_template, state, locale=state.get("locale", "en-US")
        ),
        pre_model_hook=pre_model_hook,
    )
    logger.info(f"Agent '{agent_name}' created successfully")
    
    return agent
