"""
api/main.py
-----------
FastAPI application entry point for the ICU CDS-Agent.

Endpoints:
  POST /api/auth/register    — create account
  POST /api/auth/login       — get JWT token
  POST /api/chat             — run agent, return response + confidence + citations
  POST /api/ingest           — trigger document ingestion pipeline
  GET  /api/history/{id}     — retrieve session conversation history
  GET  /api/patients         — list available patient IDs
  GET  /api/health           — health check

CORS enabled for React dev server (localhost:5173).
"""

import os
import uuid
import logging
from datetime import datetime, timedelta
from pathlib import Path
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# Load environment variables from .env before reading config values.
load_dotenv()

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm

import jwt
import bcrypt

from src.api.schemas import (
    ChatRequest, ChatResponse,
    RegisterRequest, LoginRequest, TokenResponse,
    IngestResponse, HistoryResponse, HealthResponse,
)
from src.memory.long_term import (
    init_db, save_message, get_history, create_session,
    create_user, get_user_by_username, get_patient_facts,
)
from src.agent.graph import run_agent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
JWT_SECRET    = os.getenv("JWT_SECRET", "icu-cds-agent-dev-secret-change-in-prod")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = 24

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")

# Known patient IDs (from synthetic data)
AVAILABLE_PATIENTS = [
    {"id": "P001", "name": "James Harrington", "diagnosis": "Septic Shock"},
    {"id": "P002", "name": "Maria Santos",     "diagnosis": "Severe ARDS"},
    {"id": "P003", "name": "Robert Chen",      "diagnosis": "AKI Stage 3"},
    {"id": "P004", "name": "Dorothy Williams", "diagnosis": "Cardiogenic Shock"},
    {"id": "P005", "name": "Ahmed Al-Rashid",  "diagnosis": "Severe Pneumonia"},
]


# ---------------------------------------------------------------------------
# Lifespan — startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize DB and pre-compile graph on startup."""
    logger.info("Starting ICU CDS-Agent API...")
    init_db()

    # Pre-compile LangGraph (avoids cold-start on first request)
    try:
        from src.agent.graph import get_compiled_graph
        get_compiled_graph()
        logger.info("LangGraph pre-compiled")
    except Exception as e:
        logger.warning(f"Graph pre-compilation failed (will retry on first request): {e}")

    yield
    logger.info("Shutting down ICU CDS-Agent API")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="ICU Clinical Decision Support Agent",
    description="Agentic Multimodal RAG system for ICU clinical queries",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",   # Vite dev server
        "http://localhost:3000",   # alternative
        "http://localhost:80",
        "http://frontend:80",      # Docker service name
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------

def _create_token(user_id: int, username: str) -> str:
    payload = {
        "sub"     : str(user_id),
        "username": username,
        "exp"     : datetime.utcnow() + timedelta(hours=JWT_EXPIRE_HOURS),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def _decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


async def get_current_user(token: str = Depends(oauth2_scheme)) -> dict:
    """JWT dependency — injects current user into protected routes."""
    return _decode_token(token)


# ---------------------------------------------------------------------------
# Auth routes
# ---------------------------------------------------------------------------

@app.post("/api/auth/register", response_model=TokenResponse, status_code=201)
async def register(body: RegisterRequest):
    """Register a new user account."""
    password_hash = bcrypt.hashpw(body.password.encode(), bcrypt.gensalt()).decode()
    user_id = create_user(body.username, password_hash)
    if user_id is None:
        raise HTTPException(status_code=400, detail="Username already taken")
    token = _create_token(user_id, body.username)
    return TokenResponse(access_token=token, token_type="bearer", username=body.username)


@app.post("/api/auth/login", response_model=TokenResponse)
async def login(form: OAuth2PasswordRequestForm = Depends()):
    """Login and receive JWT token."""
    user = get_user_by_username(form.username)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    if not bcrypt.checkpw(form.password.encode(), user["password_hash"].encode()):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = _create_token(user["id"], user["username"])
    return TokenResponse(access_token=token, token_type="bearer", username=user["username"])


# ---------------------------------------------------------------------------
# Chat route — core agent endpoint
# ---------------------------------------------------------------------------

@app.post("/api/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    current_user: dict = Depends(get_current_user),
):
    """
    Run the LangGraph agent on the user's query.

    - session_id scopes conversation memory
    - patient_id filters all retrieval to that patient + guidelines
    - Returns response, confidence level, citations, and reasoning trace
    """
    # Generate session_id if not provided
    session_id = body.session_id or str(uuid.uuid4())
    user_id    = int(current_user["sub"])

    # Create session record in DB (idempotent)
    create_session(session_id, body.patient_id, user_id)

    logger.info(
        f"Chat | user={current_user['username']} | "
        f"session={session_id} | patient={body.patient_id}"
    )

    # Persist user message
    save_message(session_id, "user", body.message)

    # Run the agent
    result = run_agent(
        query=body.message,
        session_id=session_id,
        patient_id=body.patient_id,
    )

    # Persist assistant response
    save_message(
        session_id,
        "assistant",
        result["response"],
        confidence=result.get("confidence_level"),
    )

    return ChatResponse(
        session_id       = session_id,
        response         = result["response"],
        confidence_level = result["confidence_level"],
        confidence_score = result["confidence_score"],
        escalation_flag  = result["escalation_flag"],
        citations        = result["citations"],
        reasoning_trace  = result["reasoning_trace"],
    )


# ---------------------------------------------------------------------------
# Ingestion route
# ---------------------------------------------------------------------------

@app.post("/api/ingest", response_model=IngestResponse)
async def ingest(
    current_user: dict = Depends(get_current_user),
    force_recreate: bool = False,
):
    """
    Triggers the full document ingestion pipeline.
    Loads all files from data_source/, chunks, embeds, and indexes into Weaviate.
    force_recreate=True drops and recreates all Weaviate collections.
    """
    logger.info(f"Ingestion triggered by user={current_user['username']}")
    try:
        from src.vector_db.indexer import run_full_ingestion
        stats = run_full_ingestion(
            data_dir="data_source",
            force_recreate=force_recreate,
        )
        return IngestResponse(
            status="success",
            total_docs=stats.get("total_docs", 0),
            total_chunks=stats.get("total_chunks", 0),
            indexed=stats.get("indexed", 0),
            errors=stats.get("errors", 0),
        )
    except Exception as e:
        logger.error(f"Ingestion error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")


# ---------------------------------------------------------------------------
# History route
# ---------------------------------------------------------------------------

@app.get("/api/history/{session_id}", response_model=HistoryResponse)
async def history(
    session_id: str,
    current_user: dict = Depends(get_current_user),
):
    """Returns conversation history for a session."""
    messages = get_history(session_id, limit=100)
    return HistoryResponse(session_id=session_id, messages=messages)


# ---------------------------------------------------------------------------
# Patients route
# ---------------------------------------------------------------------------

@app.get("/api/patients")
async def patients(current_user: dict = Depends(get_current_user)):
    """Returns available patient list with their IDs and diagnoses."""
    return {"patients": AVAILABLE_PATIENTS}


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/api/health", response_model=HealthResponse)
async def health():
    """Simple health check — returns status and version."""
    return HealthResponse(status="ok", version="1.0.0")
