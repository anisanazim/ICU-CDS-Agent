"""
nodes/confidence_scorer.py
--------------------------
Node 5: Clinical Confidence + Escalation Mechanism

Computes a composite confidence score from three signals:
  1. Retrieval quality   — mean hybrid relevance score of retrieved chunks
  2. Source trust weight — guidelines > patient_records > web results
  3. LLM self-assessment — model rates its own confidence on the query

Composite score -> confidence level:
  >= 0.75  : HIGH     (guideline-supported answer)
  0.50-0.74: MODERATE (verify with clinical judgment)
  < 0.50   : LOW      (recommend human review — escalate)

Additionally applies a SAFETY OVERRIDE:
  Any query involving drug dosing, diagnosis recommendation, or treatment
  decision appends a mandatory clinical disclaimer regardless of confidence.
"""

import logging
import os
import re
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from src.agent.state import AgentState

logger = logging.getLogger(__name__)

PRIMARY_LLM_MODEL = os.getenv("LLM_PRIMARY_MODEL", "gpt-4o-mini")
FALLBACK_LLM_MODEL = os.getenv("LLM_FALLBACK_MODEL", "llama-3.1-70b")

# ---------------------------------------------------------------------------
# Source trust weights — how much to trust each source type
# ---------------------------------------------------------------------------
SOURCE_WEIGHTS = {
    "guideline"    : 1.0,   # peer-reviewed, evidence-based guidelines
    "clinical_note": 0.85,  # authored by clinicians, patient-specific
    "patient_record": 0.80, # structured data, high accuracy
    "radiology"    : 0.85,  # radiologist-authored reports
    "web"          : 0.55,  # external sources, variable quality
    "unknown"      : 0.50,
}

# Safety-sensitive query patterns — always append clinical disclaimer
SAFETY_PATTERNS = [
    r"\bdos(?:e|ing|ages?)\b",
    r"\bprescri(?:be|ption)\b",
    r"\bdiagnos(?:e|is|tic)\b",
    r"\btreat(?:ment|ing|ed)\b",
    r"\badminister\b",
    r"\bstart\b.{0,20}\b(?:drug|medication|infusion|antibiotic)\b",
    r"\bshould (?:we|i|the patient)\b",
    r"\brecommend\b",
]
_SAFETY_RE = re.compile("|".join(SAFETY_PATTERNS), re.IGNORECASE)

SAFETY_DISCLAIMER = (
    "\n\n---\n"
    "⚕️ **Clinical Decision Support Disclaimer:** This response is generated from indexed "
    "clinical guidelines and synthetic patient data for educational and decision-support purposes. "
    "It does NOT replace clinical judgment. Always verify recommendations with current institutional "
    "protocols, patient-specific factors, and qualified healthcare professionals before acting."
)


# ---------------------------------------------------------------------------
# LLM self-assessment schema
# ---------------------------------------------------------------------------

class SelfAssessment(BaseModel):
    """LLM rates its own confidence in answering the query."""
    confidence_score: float = Field(
        ge=0.0, le=1.0,
        description="Your confidence in providing an accurate, complete, evidence-based answer. 0.0=no confidence, 1.0=fully confident."
    )
    grounded: bool = Field(
        description="True if your answer is grounded in the retrieved context. False if you're relying on general knowledge."
    )
    uncertainty_reason: str = Field(
        description="If confidence < 0.75, briefly state why (missing data, conflicting sources, complex scenario, etc.). Empty string if high confidence."
    )


SELF_ASSESS_PROMPT = """You are assessing your own ability to answer a clinical query accurately.

Query: {query}

Retrieved context summary:
- Number of relevant chunks: {num_chunks}
- Source types: {source_types}
- Highest relevance score: {max_score:.2f}
- Structured patient data (exact Excel columns): {structured_data_status}
- Structured alerts fired: {alert_count}
- Web results available: {has_web}

CALIBRATION RULES:
- If structured data says "available" the numeric values are EXACT direct column reads.
  Add 0.10-0.20 to your base confidence when this is present.
- Retrieval scores 0.4-0.6 are NORMAL for clinical text — do not penalize heavily.
- An answer backed by exact patient data AND matching guidelines warrants >= 0.75 confidence.
- Only score below 0.60 if data is genuinely missing or conflicting.

Rate your confidence in answering this query accurately and completely."""


def _compute_structured_bonus(patient_context: str | None) -> tuple[float, int]:
    """
    Signal 3: structured XLSX data quality bonus.
    Returns a value on 0.0-1.0 scale (like all other signals)
    so the 0.20 weight applies correctly.

    BUG FIX: Previously returned 0.10/0.15/0.20 as the bonus value,
    which got multiplied by the 0.20 weight → max contribution 0.04.
    Now returns 0.5/0.75/1.0 → max contribution 0.20 as intended.

      0 alerts  → 0.50 (data loaded, patient stable — moderate confidence boost)
      1-2 alerts → 0.75 (alerts fired — good confidence boost)
      3+ alerts  → 1.00 (rich clinical picture — full confidence boost)
      unavailable → 0.00
    """
    if not patient_context or "direct Excel column read" not in patient_context:
        return 0.0, 0
    alert_count = patient_context.count("[ALERT]")
    if alert_count >= 3:
        return 1.00, alert_count
    elif alert_count >= 1:
        return 0.75, alert_count
    else:
        return 0.50, alert_count


def _compute_retrieval_score(chunks: list[dict]) -> float:
    """Mean relevance score of retrieved chunks, capped at 1.0."""
    if not chunks:
        return 0.0
    scores = [c.get("score", 0.0) for c in chunks]
    return min(1.0, sum(scores) / len(scores))


def _compute_source_trust(chunks: list[dict], web_results: list[dict]) -> float:
    """Weighted average trust score across all retrieved sources."""
    all_sources = chunks + web_results
    if not all_sources:
        return 0.0
    weights = [SOURCE_WEIGHTS.get(c.get("doc_type", "unknown"), 0.5) for c in all_sources]
    return sum(weights) / len(weights)


def _get_llm_self_score(
    query: str,
    chunks: list[dict],
    web_results: list[dict],
    patient_context: str | None,
    structured_bonus: float = 0.0,
    alert_count: int = 0,
) -> tuple[float, str]:
    """Asks LLM to rate its own confidence. Returns (score, reason)."""

    source_types = list(set(c.get("doc_type", "unknown") for c in chunks))
    max_score    = max((c.get("score", 0.0) for c in chunks), default=0.0)

    structured_status = (
        f"available — {alert_count} alert(s) from exact column comparison"
        if structured_bonus > 0
        else "unavailable — values from text parsing only"
    )

    prompt = SELF_ASSESS_PROMPT.format(
        query=query,
        num_chunks=len(chunks),
        source_types=", ".join(source_types) if source_types else "none",
        max_score=max_score,
        structured_data_status=structured_status,
        alert_count=alert_count,
        has_web="yes" if web_results else "no",
    )

    try:
        llm = ChatOpenAI(model=PRIMARY_LLM_MODEL, temperature=0).with_structured_output(SelfAssessment)
        assessment: SelfAssessment = llm.invoke([
            SystemMessage(content="You are a conservative clinical AI safety assessor."),
            HumanMessage(content=prompt),
        ])
        return assessment.confidence_score, assessment.uncertainty_reason
    except Exception as primary_err:
        logger.warning(
            f"Self-assessment primary model '{PRIMARY_LLM_MODEL}' failed: {primary_err}. "
            f"Trying fallback '{FALLBACK_LLM_MODEL}'."
        )
        try:
            llm = ChatOpenAI(model=FALLBACK_LLM_MODEL, temperature=0).with_structured_output(SelfAssessment)
            assessment = llm.invoke([
                SystemMessage(content="You are a conservative clinical AI safety assessor."),
                HumanMessage(content=prompt),
            ])
            return assessment.confidence_score, assessment.uncertainty_reason
        except Exception as fallback_err:
            logger.error(f"Self-assessment LLM error: {fallback_err}")
            return 0.6, f"Self-assessment unavailable: {fallback_err}"


def confidence_scorer(state: AgentState) -> AgentState:
    """
    Computes composite confidence score and assigns HIGH / MODERATE / LOW level.
    Sets escalation_flag=True when level is LOW.
    """
    query          = state["query"]
    chunks         = state.get("retrieved_chunks", [])
    web_results    = state.get("web_results", [])
    patient_context = state.get("patient_context")

    # --- Signal 1: Retrieval quality (35% weight) ---
    retrieval_score = _compute_retrieval_score(chunks)

    # --- Signal 2: Source trust (25% weight) ---
    source_trust = _compute_source_trust(chunks, web_results)

    # --- Signal 3: Structured data bonus (20% weight) — NEW ---
    # Was missing before — scorer was blind to whether XLSX data fired
    structured_bonus, alert_count = _compute_structured_bonus(patient_context)

    # --- Signal 4: LLM self-assessment (20% weight) ---
    llm_score, uncertainty_reason = _get_llm_self_score(
        query, chunks, web_results, patient_context,
        structured_bonus, alert_count,
    )

    # Composite: 0.35 + 0.25 + 0.20 + 0.20 = 1.0
    composite = (
        0.35 * retrieval_score  +
        0.25 * source_trust     +
        0.20 * structured_bonus +
        0.20 * llm_score
    )
    composite = round(min(1.0, max(0.0, composite)), 3)

    # Determine confidence level and escalation
    if composite >= 0.75:
        level = "HIGH"
        escalate = False
        level_reasoning = "Strong retrieval relevance and high-trust guideline sources."
    elif composite >= 0.50:
        level = "MODERATE"
        escalate = False
        level_reasoning = (
            f"Moderate confidence — {uncertainty_reason or 'some uncertainty in retrieved context'}. "
            "Verify with clinical judgment."
        )
    else:
        level = "LOW"
        escalate = True
        level_reasoning = (
            f"Low confidence — {uncertainty_reason or 'insufficient or low-quality retrieved context'}. "
            "Human expert review strongly recommended."
        )

    # Safety override: apply disclaimer for sensitive query types
    safety_triggered = bool(_SAFETY_RE.search(query))

    logger.info(
        f"Confidence: {composite:.3f} -> {level} "
        f"(retrieval={retrieval_score:.2f}, trust={source_trust:.2f}, "
        f"structured={structured_bonus:.2f}, llm={llm_score:.2f})"
    )

    confidence_reasoning = (
        f"Score {composite:.3f} = "
        f"retrieval({retrieval_score:.2f})×0.35 + "
        f"source_trust({source_trust:.2f})×0.25 + "
        f"structured({structured_bonus:.2f})×0.20 + "
        f"llm_self({llm_score:.2f})×0.20. "
        f"Structured alerts: {alert_count}. "
        f"{level_reasoning}"
        f"{' | Safety disclaimer triggered.' if safety_triggered else ''}"
    )

    trace = state.get("reasoning_trace") or []
    trace.append({
        "node"  : "confidence_scorer",
        "action": f"Confidence: {level} ({composite:.2f}){' — ESCALATING' if escalate else ''}",
        "detail": confidence_reasoning,
    })

    return {
        **state,
        "confidence_score"    : composite,
        "confidence_level"    : level,
        "escalation_flag"     : escalate,
        "confidence_reasoning": confidence_reasoning,
        "reasoning_trace"     : trace,
        # Attach safety flag to state for response_generator
        "_safety_triggered"   : safety_triggered,
    }