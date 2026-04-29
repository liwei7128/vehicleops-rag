"""Pydantic schemas for API request/response models."""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., description="User question about vehicle maintenance")


class QueryResponse(BaseModel):
    answer: str = Field(..., description="Generated answer")
    source: str = Field("rag", description="Source module: rag or agent")


class AgentRequest(BaseModel):
    message: str = Field(..., description="User message for the AI agent")


class AgentResponse(BaseModel):
    answer: str = Field(..., description="Agent response")
    source: str = Field("agent", description="Source module")


class IngestRequest(BaseModel):
    data_dir: str = Field(
        default="./data/manuals",
        description="Directory containing vehicle maintenance documents",
    )


class IngestResponse(BaseModel):
    status: str = Field(..., description="Ingestion status")
    chunk_count: int = Field(0, description="Number of document chunks created")
    message: str = Field("", description="Status message")
