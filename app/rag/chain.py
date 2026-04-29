"""RAG chain that ties together retrieval and generation."""

from typing import List

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS

from app.config import settings
from app.rag.retriever import build_hybrid_retriever


# Prompt template for vehicle maintenance Q&A
RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "你是一个专业的车辆运维知识助手。你的任务是基于提供的技术文档内容，"
        "准确回答用户关于车辆维修、故障诊断、保养维护等方面的问题。\n\n"
        "规则：\n"
        "1. 仅基于提供的上下文信息回答问题，不要编造信息\n"
        "2. 如果上下文不足以回答问题，请明确说明「根据现有文档无法完整回答」\n"
        "3. 回答时引用相关的文档来源\n"
        "4. 使用清晰、专业的中文表述\n\n"
        "上下文信息：\n{context}",
    ),
    ("human", "{question}"),
])


def format_docs(docs: List[Document]) -> str:
    """Format retrieved documents into a single context string."""
    return "\n\n---\n\n".join(
        f"来源 [{i+1}]: {doc.page_content}"
        for i, doc in enumerate(docs)
    )


def build_rag_chain(vector_store: FAISS, documents: List[Document]):
    """Build the complete RAG chain.

    Pipeline: question -> retrieve -> format -> prompt -> LLM -> answer
    """
    retriever = build_hybrid_retriever(vector_store, documents)

    llm_kwargs = {
        "model": settings.openai_model,
        "temperature": 0.1,
        "openai_api_key": settings.openai_api_key,
    }
    if settings.openai_api_base:
        llm_kwargs["base_url"] = settings.openai_api_base
    llm = ChatOpenAI(**llm_kwargs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    return chain
