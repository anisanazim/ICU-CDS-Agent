"""
memory/long_term.py
--------------------
SQLite-backed long-term memory for the ICU CDS-Agent.

Stores patient-scoped clinical facts extracted from conversations,
persisting them across sessions. Examples of stored facts:
  - "Patient P001 had peak lactate 4.2 mmol/L on ICU Day 1"
  - "Patient P002 was prone-positioned starting Day 2"

Also stores full conversation history per session for the
GET /api/history/{session_id} endpoint.
"""

import sqlite3
import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# Database stored in project root
DB_PATH = Path(__file__).resolve().parents[3] / "icu_memory.db"


def _get_conn() -> sqlite3.Connection:
    """Returns a SQLite connection with WAL mode for concurrent access."""
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Creates tables if they don't exist. Called at FastAPI startup."""
    conn = _get_conn()
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT    UNIQUE NOT NULL,
                password_hash TEXT    NOT NULL,
                created_at    TEXT    DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS sessions (
                session_id  TEXT PRIMARY KEY,
                user_id     INTEGER REFERENCES users(id),
                patient_id  TEXT,
                created_at  TEXT DEFAULT (datetime('now')),
                updated_at  TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS conversation_history (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT    NOT NULL,
                role        TEXT    NOT NULL,   -- 'user' | 'assistant'
                content     TEXT    NOT NULL,
                confidence  TEXT,               -- HIGH | MODERATE | LOW
                timestamp   TEXT    DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS patient_facts (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id  TEXT    NOT NULL,
                fact_key    TEXT    NOT NULL,   -- e.g. 'peak_lactate', 'vasopressor_start'
                fact_value  TEXT    NOT NULL,
                source      TEXT,               -- session_id that produced this fact
                confidence  REAL    DEFAULT 0.8,
                timestamp   TEXT    DEFAULT (datetime('now')),
                UNIQUE(patient_id, fact_key)    -- one fact per key per patient
            );

            CREATE INDEX IF NOT EXISTS idx_history_session
                ON conversation_history(session_id);
            CREATE INDEX IF NOT EXISTS idx_facts_patient
                ON patient_facts(patient_id);
        """)
        conn.commit()
        logger.info(f"Database initialized at {DB_PATH}")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Conversation history
# ---------------------------------------------------------------------------

def save_message(
    session_id: str,
    role: str,
    content: str,
    confidence: str | None = None,
) -> None:
    """Appends a message to the conversation history."""
    conn = _get_conn()
    try:
        conn.execute(
            "INSERT INTO conversation_history (session_id, role, content, confidence) "
            "VALUES (?, ?, ?, ?)",
            (session_id, role, content, confidence),
        )
        # Update session timestamp
        conn.execute(
            "UPDATE sessions SET updated_at = datetime('now') WHERE session_id = ?",
            (session_id,),
        )
        conn.commit()
    finally:
        conn.close()


def get_history(session_id: str, limit: int = 50) -> list[dict]:
    """Retrieves conversation history for a session."""
    conn = _get_conn()
    try:
        rows = conn.execute(
            "SELECT role, content, confidence, timestamp FROM conversation_history "
            "WHERE session_id = ? ORDER BY id ASC LIMIT ?",
            (session_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_all_sessions(user_id: int | None = None) -> list[dict]:
    """Returns all sessions, optionally filtered by user."""
    conn = _get_conn()
    try:
        if user_id:
            rows = conn.execute(
                "SELECT session_id, patient_id, created_at, updated_at FROM sessions "
                "WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT session_id, patient_id, created_at, updated_at FROM sessions "
                "ORDER BY updated_at DESC LIMIT 50"
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def create_session(session_id: str, patient_id: str | None, user_id: int | None) -> None:
    """Creates a new session record."""
    conn = _get_conn()
    try:
        conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, patient_id, user_id) VALUES (?, ?, ?)",
            (session_id, patient_id, user_id),
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Patient long-term facts
# ---------------------------------------------------------------------------

def upsert_patient_fact(
    patient_id: str,
    fact_key: str,
    fact_value: str,
    source_session: str,
    confidence: float = 0.8,
) -> None:
    """
    Inserts or updates a patient fact.
    fact_key examples: 'peak_lactate', 'vasopressor_start_day', 'prone_positioning'
    """
    conn = _get_conn()
    try:
        conn.execute(
            """INSERT INTO patient_facts (patient_id, fact_key, fact_value, source, confidence)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(patient_id, fact_key) DO UPDATE SET
                 fact_value = excluded.fact_value,
                 source     = excluded.source,
                 confidence = excluded.confidence,
                 timestamp  = datetime('now')""",
            (patient_id, fact_key, fact_value, source_session, confidence),
        )
        conn.commit()
    finally:
        conn.close()


def get_patient_facts(patient_id: str) -> dict[str, str]:
    """Returns all stored facts for a patient as {fact_key: fact_value}."""
    conn = _get_conn()
    try:
        rows = conn.execute(
            "SELECT fact_key, fact_value FROM patient_facts WHERE patient_id = ?",
            (patient_id,),
        ).fetchall()
        return {r["fact_key"]: r["fact_value"] for r in rows}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Auth helpers (simple bcrypt-based)
# ---------------------------------------------------------------------------

def create_user(username: str, password_hash: str) -> int | None:
    """Creates a user. Returns user_id or None if username taken."""
    conn = _get_conn()
    try:
        cursor = conn.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, password_hash),
        )
        conn.commit()
        return cursor.lastrowid
    except sqlite3.IntegrityError:
        return None  # username already exists
    finally:
        conn.close()


def get_user_by_username(username: str) -> dict | None:
    """Returns user record dict or None."""
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (username,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()
