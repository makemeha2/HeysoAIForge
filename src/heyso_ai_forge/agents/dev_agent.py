"""LangGraph ReAct dev agent construction."""
from __future__ import annotations

from langchain.chat_models import init_chat_model
from langgraph.prebuilt import create_react_agent

from ..config import RoleConfig
from .tools import make_dev_tools


def build_dev_agent(role_config: RoleConfig, *, role: str | None = None, system_prompt: str):
    """Build a tool-calling ReAct agent for a BE/FE developer role."""
    model = init_chat_model(role_config.model)
    tools = make_dev_tools(role_config.working_directory, role=role or role_config.role)
    return create_react_agent(model, tools, prompt=system_prompt)
