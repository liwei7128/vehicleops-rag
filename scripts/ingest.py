"""Document ingestion script.

Usage:
    python scripts/ingest.py --data-dir ./data/manuals

This script loads, chunks, and indexes vehicle maintenance documents
into a FAISS vector store for use by the RAG pipeline and AI Agent.
"""

import argparse
from pathlib import Path

from app.rag.document_loader import load_documents, chunk_documents
from app.rag.embedding import create_vector_store


def main():
    parser = argparse.ArgumentParser(
        description="Ingest vehicle maintenance documents into vector store"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data/manuals",
        help="Directory containing vehicle maintenance documents",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: data directory {data_dir} does not exist.")
        return

    print(f"Loading documents from {data_dir}...")
    docs = load_documents(str(data_dir))
    if not docs:
        print("No supported documents found. Place .pdf, .txt, or .md files in data/manuals/")
        return

    print(f"Loaded {len(docs)} document(s). Chunking...")
    chunks = chunk_documents(docs)
    print(f"Created {len(chunks)} chunks.")

    print("Creating vector store...")
    create_vector_store(chunks)
    print(f"Vector store saved. Ready for RAG and Agent queries.")


if __name__ == "__main__":
    main()
