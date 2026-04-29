"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    # OpenAI / OpenAI-compatible API (supports ZhipuAI, DeepSeek, etc.)
    # Chat LLM (DeepSeek, etc.)
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    openai_api_base: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_BASE", "")
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")
    )

    # Embedding (Baidu Qianfan, etc.)
    openai_embedding_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_API_KEY", "")
    )
    openai_embedding_api_base: str = field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_API_BASE", "")
    )
    openai_embedding_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002")
    )

    # Embedding
    embedding_provider: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "openai")
    )
    local_embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"
        )
    )

    # Vector store
    vector_store_path: str = field(
        default_factory=lambda: os.getenv(
            "VECTOR_STORE_PATH",
            str(Path(__file__).parent.parent / "data" / "vector_store"),
        )
    )

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Server
    host: str = field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = int(os.getenv("PORT", "8000"))

    # Retrieval
    top_k: int = 4


settings = Settings()
