"""
api/schemas.py
--------------
Pydantic models for all FastAPI request and response bodies.
"""

from pydantic import BaseModel, Field
from typing import Optional


# ---------------------------------------------------------------------------
# Auth schemas
# ---------------------------------------------------------------------------

class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=6)


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type  : str = "bearer"
    username    : str


# ---------------------------------------------------------------------------
# Chat schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message   : str            = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str]  = Field(None, description="Existing session ID for continuity")
    patient_id: Optional[str]  = Field(None, description="Patient ID to scope retrieval (e.g. P001)")


class CitationItem(BaseModel):
    source   : str
    doc_type : str
    excerpt  : str
    score    : float
    modality : str = "text"


class TraceItem(BaseModel):
    node  : str
    action: str
    detail: str


class ChatResponse(BaseModel):
    session_id       : str
    response         : str
    confidence_level : str   = Field(..., description="HIGH | MODERATE | LOW")
    confidence_score : float = Field(..., ge=0.0, le=1.0)
    escalation_flag  : bool
    citations        : list[CitationItem]
    reasoning_trace  : list[TraceItem]


# ---------------------------------------------------------------------------
# Ingestion schemas
# ---------------------------------------------------------------------------

class IngestResponse(BaseModel):
    status      : str
    total_docs  : int
    total_chunks: int
    indexed     : int
    errors      : int


# ---------------------------------------------------------------------------
# History schemas
# ---------------------------------------------------------------------------

class MessageItem(BaseModel):
    role      : str
    content   : str
    confidence: Optional[str] = None
    timestamp : str


class HistoryResponse(BaseModel):
    session_id: str
    messages  : list[MessageItem]


# ---------------------------------------------------------------------------
# Health schema
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status : str
    version: str
