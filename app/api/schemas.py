from __future__ import annotations

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(5, ge=1, le=50)
    mode: str = Field("hybrid", pattern="^(bm25|dense|hybrid)$")
    rerank: bool = True
    doc_ids: list[str] | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    doc_ids: list[str] | None = None
    include_context: bool = False


class AgentRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    max_steps: int = Field(6, ge=1, le=12)
