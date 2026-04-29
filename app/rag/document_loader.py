"""Document loading and chunking utilities for the RAG pipeline."""

import os
from typing import List

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader


def load_documents(data_dir: str) -> List[Document]:
    """Load all documents from the given directory.

    Supports .pdf, .txt, and .md files.
    """
    documents = []
    for root, _, files in os.walk(data_dir):
        for filename in files:
            filepath = os.path.join(root, filename)
            try:
                if filename.endswith(".pdf"):
                    loader = PyPDFLoader(filepath)
                    documents.extend(loader.load())
                elif filename.endswith((".txt", ".md")):
                    loader = TextLoader(filepath, encoding="utf-8")
                    documents.extend(loader.load())
            except Exception as e:
                print(f"Warning: failed to load {filepath}: {e}")
    return documents


def chunk_documents(documents: List[Document]) -> List[Document]:
    """Split documents into chunks using two-level strategy.

    Level 1: Split by Markdown headers (preserves document structure).
    Level 2: Further split large sections using RecursiveCharacterTextSplitter.
    """
    # Level 1: split by markdown headers
    headers_to_split_on = [
        ("#", "Header1"),
        ("##", "Header2"),
        ("###", "Header3"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on
    )

    # Level 2: recursive character split for further chunking
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=64,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )

    all_chunks = []
    for doc in documents:
        # Try markdown splitting first
        try:
            md_chunks = markdown_splitter.split_text(doc.page_content)
            for chunk in md_chunks:
                chunk.metadata.update(doc.metadata)
            refined = char_splitter.split_documents(md_chunks)
            all_chunks.extend(refined)
        except Exception:
            # Fallback: directly use char splitter
            doc.metadata["source"] = doc.metadata.get("source", "unknown")
            refined = char_splitter.split_documents([doc])
            all_chunks.extend(refined)

    return all_chunks
