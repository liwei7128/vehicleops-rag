"""Conversation memory management for the Agent."""

from langchain_classic.memory import ConversationSummaryMemory
from langchain_openai import ChatOpenAI

from app.config import settings


def build_conversation_memory():
    """Build conversation memory using summary-based approach."""
    llm_kwargs = {
        "model": settings.openai_model,
        "temperature": 0,
        "openai_api_key": settings.openai_api_key,
    }
    if settings.openai_api_base:
        llm_kwargs["base_url"] = settings.openai_api_base
    llm = ChatOpenAI(**llm_kwargs)
    return ConversationSummaryMemory(
        llm=llm,
        memory_key="chat_history",
        return_messages=True,
    )
