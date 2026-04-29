"""RAG API routes."""

from fastapi import APIRouter, HTTPException

from app.config import settings
from app.rag.document_loader import load_documents, chunk_documents
from app.rag.embedding import load_vector_store, create_vector_store
from app.rag.chain import build_rag_chain
from app.api.schemas import QueryRequest, QueryResponse, IngestRequest, IngestResponse

router = APIRouter(prefix="/rag", tags=["RAG"])

# Global state - initialized on first use
_vector_store = None
_documents = None
_rag_chain = None


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Ask a question using the RAG pipeline."""
    global _rag_chain
    if _rag_chain is None:
        _initialize()
    if _rag_chain is None:
        raise HTTPException(
            status_code=503,
            detail="知识库未初始化，请先调用 /rag/ingest 导入文档。",
        )
    answer = _rag_chain.invoke(request.question)
    return QueryResponse(answer=answer, source="rag")


@router.post("/ingest", response_model=IngestResponse)
async def ingest(request: IngestRequest = IngestRequest()):
    """Ingest documents into the vector store."""
    global _vector_store, _documents, _rag_chain
    try:
        docs = load_documents(request.data_dir)
        if not docs:
            return IngestResponse(
                status="warning",
                chunk_count=0,
                message=f"未在 {request.data_dir} 中找到支持的文档（pdf/txt/md）。",
            )
        chunks = chunk_documents(docs)
        if settings.openai_api_key:
            _vector_store = create_vector_store(chunks)
        else:
            return IngestResponse(
                status="error",
                message="需要配置 OPENAI_API_KEY 才能创建向量索引。",
            )
        _documents = chunks
        _rag_chain = build_rag_chain(_vector_store, _documents)
        return IngestResponse(
            status="success",
            chunk_count=len(chunks),
            message=f"成功导入并索引 {len(chunks)} 个文档片段。",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _initialize():
    """Lazy initialization of the RAG pipeline."""
    global _vector_store, _documents, _rag_chain
    if _rag_chain is not None:
        return
    _vector_store = load_vector_store()
    if _vector_store is None:
        return
    _documents = []
    _rag_chain = build_rag_chain(_vector_store, _documents)
