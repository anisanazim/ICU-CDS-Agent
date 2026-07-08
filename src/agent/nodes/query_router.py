"""
nodes/query_router.py
---------------------
Node 1: Classifies the incoming query into one of three types and
determines whether web search fallback will be needed.

Uses GPT-4o-mini with structured (Pydantic) output for reliable classification.
"""

import logging
import os
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from src.agent.state import AgentState

logger = logging.getLogger(__name__)

PRIMARY_LLM_MODEL = os.getenv("LLM_PRIMARY_MODEL", "gpt-4o-mini")
FALLBACK_LLM_MODEL = os.getenv("LLM_FALLBACK_MODEL", "llama-3.1-70b")


# ---------------------------------------------------------------------------
# Pydantic output schema for structured LLM response
# ---------------------------------------------------------------------------

class RouterDecision(BaseModel):
    """Structured output from the query router."""
    query_type: str = Field(
        description=(
            "Classification of the query. One of: "
            "'guideline_lookup' (about clinical protocols/guidelines), "
            "'patient_specific' (about this specific patient's data), "
            "'hybrid' (needs both guideline knowledge AND patient-specific data)"
        )
    )
    needs_web_search: bool = Field(
        description=(
            "True if the query likely requires current external information "
            "not found in clinical guidelines or patient records "
            "(e.g. recent drug recalls, new research, real-time data)."
        )
    )
    reasoning: str = Field(
        description="One-sentence justification for this classification."
    )


ROUTER_SYSTEM_PROMPT = """You are a clinical query classifier for an ICU decision support system.
Your role is to classify incoming clinical queries to route them to the correct data sources.

Query types:
- guideline_lookup: Questions about clinical protocols, diagnostic criteria, treatment algorithms,
  drug dosing guidelines, or evidence-based recommendations that apply generally.
  Examples: "What are the septic shock vasopressor guidelines?", "What PEEP settings for ARDS?"

- patient_specific: Questions specifically about the patient's own data — their vitals,
  lab results, medication history, trends, or clinical trajectory.
  Examples: "What is this patient's current lactate trend?", "Is their MAP stable?"

- hybrid: Questions that require BOTH patient data AND clinical guideline context to answer properly.
  Examples: "Does this patient meet septic shock criteria?", "Should we increase PEEP given her current P/F ratio?"

Web search: Set needs_web_search=True only if the question requires external/real-time information
not present in standard clinical guidelines or patient records."""


def query_router(state: AgentState) -> AgentState:
    """
    Classifies the user's query and sets query_type and needs_web_search in state.
    Adds reasoning to the reasoning_trace for UI transparency.
    """
    query      = state["query"]
    patient_id = state.get("patient_id")

    # Provide patient context hint to router
    patient_hint = (
        f"The active patient is {patient_id}. "
        if patient_id else
        "No specific patient is selected in this session. "
    )

    messages = [
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        HumanMessage(content=f"{patient_hint}Query: {query}"),
    ]

    try:
        llm = ChatOpenAI(
            model=PRIMARY_LLM_MODEL,
            temperature=0,
        ).with_structured_output(RouterDecision)
        decision: RouterDecision = llm.invoke(messages)
    except Exception as primary_err:
        logger.warning(
            f"Router primary model '{PRIMARY_LLM_MODEL}' failed: {primary_err}. "
            f"Trying fallback '{FALLBACK_LLM_MODEL}'."
        )
        try:
            llm = ChatOpenAI(
                model=FALLBACK_LLM_MODEL,
                temperature=0,
            ).with_structured_output(RouterDecision)
            decision = llm.invoke(messages)
        except Exception as fallback_err:
            logger.error(f"Router LLM error: {fallback_err} — defaulting to hybrid")
            query_type       = "hybrid"
            needs_web_search = False
            routing_reason   = f"Router error: {fallback_err}. Defaulted to hybrid."
            decision = None

    if decision is not None:
        query_type       = decision.query_type
        needs_web_search = decision.needs_web_search
        routing_reason   = decision.reasoning

    logger.info(f"Routed query as: {query_type}, web_search={needs_web_search}")

    # Append to reasoning trace for UI "Show reasoning" panel
    trace = state.get("reasoning_trace") or []
    trace.append({
        "node"  : "query_router",
        "action": f"Classified as '{query_type}'",
        "detail": routing_reason,
    })

    return {
        **state,
        "query_type"     : query_type,
        "needs_web_search": needs_web_search,
        "reasoning_trace": trace,
    }
