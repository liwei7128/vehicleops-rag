"""Hybrid retriever combining semantic search and BM25 keyword search."""

from typing import List, Union

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.vectorstores import FAISS

from app.config import settings


def build_hybrid_retriever(
    vector_store: FAISS,
    documents: List[Document],
) -> Union[BaseRetriever, EnsembleRetriever]:
    """Build an ensemble retriever combining semantic + BM25 search.

    Falls back to semantic-only search when no documents are available
    (e.g. when loading an existing vector store without re-ingesting).
    """
    semantic_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": settings.top_k},
    )

    if not documents:
        return semantic_retriever

    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = settings.top_k

    return EnsembleRetriever(
        retrievers=[semantic_retriever, bm25_retriever],
        weights=[0.6, 0.4],
    )
