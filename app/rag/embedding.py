"""Embedding and vector store management."""

import os
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS

from app.config import settings


class QianfanEmbeddings(Embeddings):
    """Custom embeddings for Baidu Qianfan V2 OpenAI-compatible API.

    Uses the OpenAI SDK directly with string input (Qianfan doesn't
    accept pre-tokenized input like native OpenAI does).
    """
    def __init__(self, model: str, api_key: str, base_url: str):
        from openai import OpenAI
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        response = self.client.embeddings.create(
            model=self.model, input=texts
        )
        return [d.embedding for d in response.data]

    def embed_query(self, text: str) -> List[float]:
        response = self.client.embeddings.create(
            model=self.model, input=[text]
        )
        return response.data[0].embedding


def get_embeddings():
    """Get the configured embedding model."""
    if settings.embedding_provider == "openai":
        kwargs = {
            "model": settings.openai_embedding_model,
            "openai_api_key": settings.openai_embedding_api_key or settings.openai_api_key,
        }
        if settings.openai_embedding_api_base:
            kwargs["openai_api_base"] = settings.openai_embedding_api_base
        elif settings.openai_api_base:
            kwargs["openai_api_base"] = settings.openai_api_base

        base_url = kwargs.get("openai_api_base", "")
        if "qianfan" in base_url:
            return QianfanEmbeddings(
                model=kwargs["model"],
                api_key=kwargs["openai_api_key"],
                base_url=base_url,
            )
        return OpenAIEmbeddings(**kwargs)
    else:
        return HuggingFaceBgeEmbeddings(
            model_name=settings.local_embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )


def create_vector_store(
    documents: List[Document],
    store_path: Optional[str] = None,
) -> FAISS:
    """Create a FAISS vector store from documents."""
    path = store_path or settings.vector_store_path
    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(documents, embeddings)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vector_store.save_local(path)
    return vector_store


def load_vector_store(
    store_path: Optional[str] = None,
) -> Optional[FAISS]:
    """Load an existing FAISS vector store."""
    path = store_path or settings.vector_store_path
    if not os.path.exists(path):
        return None
    embeddings = get_embeddings()
    return FAISS.load_local(
        path, embeddings, allow_dangerous_deserialization=True
    )
