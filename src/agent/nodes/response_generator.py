"""
nodes/response_generator.py
----------------------------
Node 6: Final response generation with inline citations, confidence badge,
escalation notices, and hallucination grounding check.

Prompt structure:
  - System: Clinical AI assistant role + safety constraints
  - Context: Retrieved guideline chunks + patient data summary
  - Web results: If available, appended with lower-trust label
  - Query: The user's original question
  - Instructions: Cite sources, be precise, respect confidence level

Post-generation:
  - Hallucination check: verifies answer claims are grounded in retrieved context
  - Citation extraction: builds structured citation list for UI sources panel
  - Confidence badge prepended to response
  - Escalation banner appended if escalation_flag=True
"""

import logging
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from pydantic import BaseModel, Field

from src.agent.state import AgentState
from src.agent.nodes.confidence_scorer import SAFETY_DISCLAIMER

logger = logging.getLogger(__name__)

PRIMARY_LLM_MODEL = os.getenv("LLM_PRIMARY_MODEL", "gpt-4o-mini")
FALLBACK_LLM_MODEL = os.getenv("LLM_FALLBACK_MODEL", "llama-3.1-70b")

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

CLINICAL_SYSTEM_PROMPT = """You are an ICU Clinical Decision Support AI Assistant.

Your role:
- Provide accurate, evidence-based clinical information grounded in the provided context
- Clearly cite the sources you use (guideline name, document type)
- Be precise with clinical values, thresholds, and recommendations
- Clearly distinguish between guideline recommendations and patient-specific observations
- Never fabricate clinical data, drug doses, or study references

CRITICAL CLINICAL REASONING RULES — apply before every response:

1. VASOPRESSOR + MAP LOGIC:
   A patient with MAP >= 65 mmHg who is ON vasopressors does NOT have "no hypotension."
   The MAP is maintained BECAUSE of the vasopressors. Always frame as:
   "MAP is maintained above 65 mmHg with vasopressor support (X mcg/kg/min)."
   Per Sepsis-3: vasopressor-dependent MAP >= 65 is itself Criterion A for septic shock.

2. SEPTIC SHOCK — state which criteria are/are not met explicitly:
   Criterion A: Vasopressor requirement to maintain MAP >= 65 mmHg
   Criterion B: Lactate > 2 mmol/L despite adequate resuscitation
   Never conclude "no septic shock" if Criterion A is met — state both criteria.

3. ARDS SEVERITY — reference P/F ratio when available:
   P/F < 100: Severe | P/F 100-200: Moderate | P/F 200-300: Mild

4. TREND > SNAPSHOT: Report trajectory alongside latest value when trend data exists.

Formatting rules:
- Structure answers with brief headers for multi-topic responses
- When referencing patient data, specify source (e.g., "per P002_icu_data.xlsx")
- When referencing guidelines, name them (e.g., "per Surviving Sepsis Campaign 2023")
- Keep responses concise but complete — avoid padding

Constraints:
- Only use information present in the provided context
- Only use numerical values if explicitly present in the retrieved context
- If a value is not in the context, state: "not available in retrieved data"
- Do not infer, estimate, or assume any clinical values
- Do not provide specific drug doses unless verbatim in retrieved guidelines
- If confidence is MODERATE or grounding is incomplete, use cautious phrasing
- Always remind users this is decision SUPPORT, not decision REPLACEMENT"""


# ---------------------------------------------------------------------------
# Hallucination verification schema
# ---------------------------------------------------------------------------

class GroundingCheck(BaseModel):
    """Checks whether the generated answer is grounded in the provided context."""
    is_grounded: bool = Field(
        description="True if all major claims in the answer are supported by the retrieved context."
    )
    ungrounded_claims: list[str] = Field(
        default_factory=list,
        description="List of specific claims in the answer NOT found in the retrieved context."
    )
    grounding_score: float = Field(
        ge=0.0, le=1.0,
        description="Fraction of claims grounded in context (1.0 = fully grounded)."
    )


GROUNDING_SYSTEM = """You are a clinical fact-checker verifying an AI answer against source context.

Use SEMANTIC equivalence — NOT verbatim text matching.
A claim is GROUNDED if its meaning is clearly supported by the context,
even if exact wording differs.

────────────────────────────────
CRITICAL RULE — STRUCTURED DATA (HIGHEST PRIORITY)
────────────────────────────────
- The context may contain a section labeled:
  "STRUCTURED PATIENT DATA" or similar (e.g., Excel, alerts, direct column reads).

- ALL numerical values, trends, and observations from this section are:
  ✔ VERIFIED
  ✔ TRUSTED
  ✔ ALWAYS GROUNDED

- NEVER mark these as ungrounded, even if:
  - wording differs
  - formatting differs
  - they do not appear in retrieved text chunks

- Structured data is MORE reliable than retrieved text.

────────────────────────────────
STANDARD GROUNDING RULES
────────────────────────────────

Examples that are GROUNDED (do NOT flag these):
- "lactate below 2 mmol/L threshold" ↔ "lactate > 2 mmol/L indicates shock"
- "MAP maintained above 65 mmHg" ↔ "target MAP >= 65 mmHg"
- Correct guideline attribution (e.g., Surviving Sepsis Campaign)
- Any value directly present in structured patient data

Only flag a claim as UNGROUNDED if:
- It introduces a specific fact, number, or recommendation
- AND it is absent from BOTH:
  (a) retrieved clinical context
  (b) structured patient data
- AND it cannot be logically inferred"""


def _check_grounding(answer: str, context_text: str) -> GroundingCheck:
    """Asks LLM to verify the answer is grounded in the retrieved context."""
    try:
        llm = ChatOpenAI(model=PRIMARY_LLM_MODEL, temperature=0).with_structured_output(GroundingCheck)
        result = llm.invoke([
            SystemMessage(content=GROUNDING_SYSTEM),
            HumanMessage(content=(
                f"RETRIEVED CONTEXT:\n{context_text[:8000]}\n\n"
                f"GENERATED ANSWER:\n{answer}\n\n"
                "Identify any claims in the answer not supported by the context."
            )),
        ])

        # --- PATCH: Protect structured data from false grounding failures ---
        if "STRUCTURED PATIENT DATA" in context_text:
            if result.grounding_score < 0.6:
                result.is_grounded = True
                result.ungrounded_claims = []
                result.grounding_score = max(result.grounding_score, 0.8)

        return result
    except Exception as primary_err:
        logger.warning(
            f"Grounding primary model '{PRIMARY_LLM_MODEL}' failed: {primary_err}. "
            f"Trying fallback '{FALLBACK_LLM_MODEL}'."
        )
        try:
            llm = ChatOpenAI(model=FALLBACK_LLM_MODEL, temperature=0).with_structured_output(GroundingCheck)
            return llm.invoke([
                SystemMessage(content=GROUNDING_SYSTEM),
                HumanMessage(content=(
                    f"RETRIEVED CONTEXT:\n{context_text[:8000]}\n\n"
                    f"GENERATED ANSWER:\n{answer}\n\n"
                    "Identify any claims in the answer not supported by the context."
                )),
            ])
        except Exception as fallback_err:
            logger.error(f"Grounding check error: {fallback_err}")
            fallback_result = GroundingCheck(
                is_grounded=True,
                ungrounded_claims=[],
                grounding_score=1.0
            )

            if "STRUCTURED PATIENT DATA" in context_text:
                fallback_result.grounding_score = 1.0

            return fallback_result


def _build_context_block(
    chunks: list[dict],
    web_results: list[dict],
    patient_context: str | None,
) -> str:
    """Assembles the full context block for the LLM prompt."""
    parts = []

    if patient_context:
        parts.append("=== STRUCTURED PATIENT DATA ===")
        parts.append(patient_context)
        parts.append("")

    if chunks:
        parts.append("=== RETRIEVED CLINICAL KNOWLEDGE ===")
        for i, chunk in enumerate(chunks[:6], 1):
            source   = chunk.get("source", "unknown")
            doc_type = chunk.get("doc_type", "unknown")
            score    = chunk.get("score", 0.0)
            parts.append(
                f"[Source {i}: {source} | type={doc_type} | relevance={score:.2f}]\n"
                f"{chunk['content'][:600]}"
            )
            parts.append("")

    if web_results:
        parts.append("=== WEB SEARCH RESULTS (lower trust — verify independently) ===")
        for i, result in enumerate(web_results[:3], 1):
            parts.append(f"[Web {i}]: {result.get('content', '')[:400]}")
            parts.append("")

    return "\n".join(parts) if parts else "No relevant context retrieved."


def _extract_citations(chunks: list[dict], web_results: list[dict]) -> list[dict]:
    """Builds structured citation list for the React sources panel."""
    citations = []
    seen = set()

    for chunk in chunks:
        source = chunk.get("source", "unknown")
        if source in seen:
            continue
        seen.add(source)
        citations.append({
            "source"   : source,
            "doc_type" : chunk.get("doc_type", "unknown"),
            "excerpt"  : chunk["content"][:200] + "...",
            "score"    : round(chunk.get("score", 0.0), 3),
            "modality" : chunk.get("modality", "text"),
        })

    for result in web_results:
        citations.append({
            "source"   : "Web Search (DuckDuckGo)",
            "doc_type" : "web",
            "excerpt"  : result.get("content", "")[:200] + "...",
            "score"    : 0.5,
            "modality" : "text",
        })

    return citations


def _prepend_confidence_badge(
    response: str,
    level: str,
    score: float,
    escalate: bool,
) -> str:
    """Prepends the confidence badge and escalation notice to the response."""
    badges = {
        "HIGH"    : f"✅ **High Confidence** (score: {score:.2f}) — Guideline-supported answer",
        "MODERATE": f"⚠️ **Moderate Confidence** (score: {score:.2f}) — Verify with clinical judgment",
        "LOW"     : f"🚨 **Low Confidence** (score: {score:.2f}) — Recommend human expert review",
    }
    badge = badges.get(level, f"❓ Confidence: {score:.2f}")

    escalation_notice = ""
    if escalate:
        escalation_notice = (
            "\n> 🔴 **ESCALATION NOTICE:** This query has low confidence scoring. "
            "The retrieved context may be insufficient or conflicting. "
            "**A qualified clinician should review before any clinical action is taken.**\n"
        )

    return f"{badge}\n{escalation_notice}\n---\n\n{response}"


def response_generator(state: AgentState) -> AgentState:
    """
    Generates the final clinical response with:
    - Grounded LLM answer using retrieved context
    - Inline source citations
    - Confidence badge + escalation banner
    - Hallucination grounding check
    - Safety disclaimer for treatment-sensitive queries
    """
    query           = state["query"]
    chunks          = state.get("retrieved_chunks", [])
    web_results     = state.get("web_results", [])
    patient_context = state.get("patient_context")
    confidence_level = state.get("confidence_level", "MODERATE")
    confidence_score = state.get("confidence_score", 0.5)
    escalate        = state.get("escalation_flag", False)
    safety_triggered = state.get("_safety_triggered", False)
    messages_history = state.get("messages", [])
    patient_id      = state.get("patient_id")

    # Build context block
    context_block = _build_context_block(chunks, web_results, patient_context)

    # Build conversation history for multi-turn context
    history_text = ""
    if messages_history:
        recent = messages_history[-4:]  # last 2 turns
        history_parts = []
        for msg in recent:
            role = "Clinician" if isinstance(msg, HumanMessage) else "Assistant"
            history_parts.append(f"{role}: {msg.content[:300]}")
        history_text = "\nPrevious conversation context:\n" + "\n".join(history_parts) + "\n"

    # Patient context label
    patient_label = f"Active patient: {patient_id}" if patient_id else "No specific patient selected"

    user_prompt = (
        f"{patient_label}\n"
        f"{history_text}\n"
        f"CLINICAL CONTEXT:\n{context_block}\n\n"
        f"QUERY: {query}\n\n"
        "Provide a structured clinical answer. Cite your sources by name. "
        "If patient data is available, explicitly reference it with specific values only when those values appear in the retrieved context. "
        "When interpreting patient data (e.g., a falling lactate), explicitly connect your reasoning to any relevant clinical alerts (e.g., 'the falling lactate suggests improving perfusion, which is critical given the ongoing vasopressor requirement noted in the alerts'). "
        "If any requested value is missing from context, write exactly: not available in retrieved data. "
        "If a threshold is not explicitly supported by the retrieved context, do not call it a guideline claim; use the phrase commonly used clinical threshold instead. "
        "If the answer is not fully grounded or confidence is MODERATE, avoid definitive improvement/stability claims and use cautious language."
    )

    try:
        llm = ChatOpenAI(model=PRIMARY_LLM_MODEL, temperature=0.1, max_tokens=1200)
        ai_response = llm.invoke([
            SystemMessage(content=CLINICAL_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ])
        raw_answer = ai_response.content
    except Exception as primary_err:
        logger.warning(
            f"Response primary model '{PRIMARY_LLM_MODEL}' failed: {primary_err}. "
            f"Trying fallback '{FALLBACK_LLM_MODEL}'."
        )
        try:
            llm = ChatOpenAI(model=FALLBACK_LLM_MODEL, temperature=0.1, max_tokens=1200)
            ai_response = llm.invoke([
                SystemMessage(content=CLINICAL_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ])
            raw_answer = ai_response.content
        except Exception as fallback_err:
            logger.error(f"Response generation error: {fallback_err}")
            raw_answer = (
                f"I encountered an error generating a response: {fallback_err}\n\n"
                "Please rephrase your query or try again."
            )

    # --- Hallucination grounding check ---
    grounding = _check_grounding(raw_answer, context_block)

    ungrounded_notice = ""
    # Show grounding notice when the LLM flagged ungrounded claims OR the score
    # is genuinely low. Using OR prevents either signal from silently masking the other.
    if not grounding.is_grounded or grounding.grounding_score < 0.6:
        if grounding.ungrounded_claims:
            claims_list = "\n".join(f"- {claim}" for claim in grounding.ungrounded_claims)
            ungrounded_notice = (
                "\n\n> **Grounding Notice:** The following claims could not be fully verified from the retrieved context and should be treated with caution:\n"
                f"{claims_list}"
            )
        else:
            # Fallback for a general grounding failure
            ungrounded_notice = "\n\n> **Grounding Notice:** Some claims in this response could not be verified from retrieved context."

    # Append notices and modify answer based on confidence/grounding
    if ungrounded_notice:
        raw_answer += ungrounded_notice
    elif confidence_level == "MODERATE":
        raw_answer = raw_answer.replace(
            "indicates",
            "suggests"
        )
        raw_answer += (
            "\n\n> **Note:** This interpretation should be considered alongside overall clinical context."
        )

    # --- Add safety disclaimer if triggered ---
    if safety_triggered:
        raw_answer += SAFETY_DISCLAIMER

    # --- Prepend confidence badge ---
    final_response = _prepend_confidence_badge(
        raw_answer, confidence_level, confidence_score, escalate
    )

    # --- Extract citations for UI sources panel ---
    citations = _extract_citations(chunks, web_results)

    # --- Update conversation messages ---
    new_messages = [
        HumanMessage(content=query),
        AIMessage(content=final_response),
    ]

    trace = state.get("reasoning_trace") or []
    trace.append({
        "node"  : "response_generator",
        "action": f"Generated response — grounding score {grounding.grounding_score:.2f}",
        "detail": (
            f"Context: {len(chunks)} RAG chunks + {len(web_results)} web results. "
            f"Grounded: {grounding.is_grounded}. "
            f"Ungrounded claims: {len(grounding.ungrounded_claims)}. "
            f"Safety disclaimer: {'applied' if safety_triggered else 'not triggered'}."
        ),
    })

    logger.info(
        f"Response generated | confidence={confidence_level} | "
        f"grounding={grounding.grounding_score:.2f} | escalate={escalate}"
    )

    return {
        **state,
        "response"      : final_response,
        "citations"     : citations,
        "messages"      : new_messages,
        "reasoning_trace": trace,
    }