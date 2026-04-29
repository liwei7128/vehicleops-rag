"""AI Agent API routes."""

from fastapi import APIRouter, HTTPException

from app.config import settings
from app.rag.document_loader import load_documents, chunk_documents
from app.rag.embedding import load_vector_store, create_vector_store
from app.agent.workflow import build_agent
from app.api.schemas import AgentRequest, AgentResponse, IngestRequest, IngestResponse

router = APIRouter(prefix="/agent", tags=["AI Agent"])

# Global state
_agent = None


@router.post("/chat", response_model=AgentResponse)
async def chat(request: AgentRequest):
    """Chat with the AI Agent."""
    global _agent
    if _agent is None:
        _initialize()
    if _agent is None:
        raise HTTPException(
            status_code=503,
            detail="Agent 未初始化，请先调用 /agent/ingest 导入文档。",
        )
    result = _agent.invoke({"input": request.message})
    return AgentResponse(answer=result["output"], source="agent")


@router.post("/ingest", response_model=IngestResponse)
async def ingest(request: IngestRequest = IngestRequest()):
    """Ingest documents and initialize the Agent."""
    global _agent
    try:
        docs = load_documents(request.data_dir)
        chunks = chunk_documents(docs) if docs else []
        if not docs:
            return IngestResponse(
                status="warning",
                chunk_count=0,
                message=f"未在 {request.data_dir} 中找到支持的文档。",
            )
        if settings.openai_api_key:
            vector_store = create_vector_store(chunks)
            _agent = build_agent(vector_store, chunks)
        else:
            return IngestResponse(
                status="error",
                message="需要配置 OPENAI_API_KEY 才能初始化 Agent。",
            )
        return IngestResponse(
            status="success",
            chunk_count=len(chunks),
            message=f"Agent 初始化完成，导入 {len(chunks)} 个文档片段。",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _initialize():
    """Lazy initialization of the Agent."""
    global _agent
    if _agent is not None:
        return
    vector_store = load_vector_store()
    if vector_store is None:
        return
    _agent = build_agent(vector_store, [])
