"""LangGraph-based AI Agent workflow with ReAct pattern."""

from typing import List

from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from app.config import settings
from app.agent.tools import KnowledgeBaseTool, FaultCodeTool, DiagnosisTool
from app.agent.memory import build_conversation_memory


# ReAct Agent Prompt Template
REACT_PROMPT = PromptTemplate.from_template(
    "你是一个智能车辆运维助手，能够使用工具来回答用户关于车辆维修、故障诊断"
    "和保养维护的问题。\n\n"
    "请遵循 ReAct（Reasoning + Acting）模式来解决问题：\n"
    "1. Thought：分析用户问题，思考需要哪些信息\n"
    "2. Action：选择并使用合适的工具\n"
    "3. Observation：观察工具返回的结果\n"
    "4. Final Answer：基于观察结果给出最终答案\n\n"
    "你可以使用以下工具：\n\n"
    "{tools}\n\n"
    "工具名称：{tool_names}\n\n"
    "使用格式：\n"
    "Action: tool_name\n"
    "Action Input: input\n\n"
    "当准备好给出最终答案时，使用：\n"
    "Action: Final Answer\n"
    "Action Input: 你的答案\n\n"
    "历史对话：\n{chat_history}\n\n"
    "用户问题：{input}\n\n"
    "{agent_scratchpad}"
)


def build_agent(
    vector_store: FAISS,
    documents: List[Document],
):
    """Build a ReAct agent for vehicle maintenance Q&A."""
    llm_kwargs = {
        "model": settings.openai_model,
        "temperature": 0.1,
        "openai_api_key": settings.openai_api_key,
    }
    if settings.openai_api_base:
        llm_kwargs["base_url"] = settings.openai_api_base
    llm = ChatOpenAI(**llm_kwargs)

    tools = [
        KnowledgeBaseTool(vector_store=vector_store, documents=documents),
        FaultCodeTool(),
        DiagnosisTool(),
    ]

    agent = create_react_agent(llm, tools, REACT_PROMPT)
    memory = build_conversation_memory()

    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5,
    )

    return agent_executor
