"""VehicleOps-RAG: FastAPI application entry point.

A RAG-based intelligent vehicle maintenance knowledge assistant with AI Agent support.
Architecture follows a microservice pattern with decoupled RAG and Agent services.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from app.config import settings
from app.api.routes_rag import router as rag_router
from app.api.routes_agent import router as agent_router

app = FastAPI(
    title="VehicleOps-RAG",
    description="智能车辆运维知识助手 - RAG + AI Agent",
    version="0.1.0",
)

# CORS configuration for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(rag_router)
app.include_router(agent_router)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "service": "vehicleops-rag",
        "embedding_provider": settings.embedding_provider,
    }


def main():
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )


if __name__ == "__main__":
    main()
