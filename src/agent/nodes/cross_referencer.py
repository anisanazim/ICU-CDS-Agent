"""
nodes/cross_referencer.py
--------------------------
Node 3: Cross-references retrieved patient data against guideline chunks.

ARCHITECTURE CHANGE:
  Previously used regex on narrative text to extract clinical values.
  This was fragile and caused hallucinations (MAP reported as 112.5 when
  actual was 78-94 mmHg) because we were parsing text we had generated
  from the structured data — throwing away precision then trying to recover it.

  Now uses TWO layers:
  1. structured_store.get_patient_structured_summary()
     → reads XLSX columns directly (exact values, no parsing)
     → direct column comparison for threshold alerts (no regex)
     → used for ALL numeric clinical values

  2. Regex scan on text chunks
     → fallback for values only in TXT/DOCX notes (FiO2 in nursing note, etc.)
     → also extracts FiO2 to compute P/F ratio with exact PaO2 from XLSX
"""

import re
import logging
from pathlib import Path
from src.agent.state import AgentState
from src.memory.structured_store import get_patient_structured_summary

logger = logging.getLogger(__name__)

FLAGS = re.IGNORECASE

# Regex used ONLY for text-based docs (TXT, DOCX) to catch values
# not available in structured XLSX — primarily FiO2 from nursing notes
TEXT_ONLY_PATTERNS = [
    ("FiO2",  r"fio2[=:\s_]+([0-9]+\.?[0-9]*)",  None, "fraction/percent", "ARDS ventilator setting"),
    ("PEEP",  r"\bpeep[=:\s]+([0-9]+\.?[0-9]*)",  5.0,  "cmH2O",           "ARDS: PEEP >=5 cmH2O"),
]


def _extract_text_only_values(text: str) -> dict:
    """
    Extracts values from free-text chunks (nursing notes, radiology reports)
    that are NOT available in structured XLSX.
    Returns {parameter_name: value}.
    """
    extracted = {}
    text_lower = text.lower()
    for (name, pattern, _, unit, _ref) in TEXT_ONLY_PATTERNS:
        matches = re.findall(pattern, text_lower, FLAGS)
        if matches:
            try:
                vals = [float(m) for m in matches if m]
                if vals:
                    extracted[name] = vals[-1]   # take last occurrence
            except ValueError:
                pass
    return extracted


def cross_referencer(state: AgentState) -> AgentState:
    """
    Builds a clinical context block combining:
      - Exact structured data from XLSX (direct column reads)
      - FiO2/PEEP from nursing notes (regex on text, these aren't in XLSX)
      - Retrieved guideline chunks for threshold context
    """
    query_type  = state.get("query_type", "hybrid")
    retrieved   = state.get("retrieved_chunks", [])
    patient_id  = state.get("patient_id")

    trace = state.get("reasoning_trace") or []

    # Guideline-only queries skip patient data entirely
    if query_type == "guideline_lookup":
        trace.append({
            "node"  : "cross_referencer",
            "action": "Skipped (guideline-only query)",
            "detail": "No patient data needed for protocol lookup.",
        })
        return {**state, "patient_context": None, "reasoning_trace": trace}

    context_parts = []
    alert_count   = 0
    data_sources  = []

    # ── Layer 1: Structured XLSX data (exact column values) ──────────────────
    structured_summary = None
    if patient_id:
        # Extract FiO2 from any retrieved text chunks (nursing notes)
        # so we can compute P/F ratio with exact PaO2 from XLSX
        all_text = "\n".join(c.get("content", "") for c in retrieved)
        text_vals = _extract_text_only_values(all_text)
        fio2_hint = text_vals.get("FiO2")

        try:
            logger.info(f"Invoking structured_store for patient_id={patient_id}")
            structured_summary = get_patient_structured_summary(
                patient_id=patient_id,
                data_dir=Path("data_source"),
                fio2_hint=fio2_hint,
            )
            context_parts.append(
                "=== STRUCTURED CLINICAL STATE (SOURCE OF TRUTH) ===\n" +
                structured_summary["formatted_summary"]
            )
            alert_count  = len([a for a in structured_summary["all_alerts"] if a.get("crossed")])
            data_sources.append("XLSX direct read")

            # Log what we found
            logger.info(
                f"Structured data loaded for {patient_id}: "
                f"{len(structured_summary['all_alerts'])} alerts "
                f"({'FiO2=' + str(fio2_hint) if fio2_hint else 'FiO2 not found in notes'})"
            )
        except Exception as e:
            logger.error(f"Structured store error for {patient_id}: {e}")

            context_parts.append(f"[Structured data unavailable: {e}]")

            # Fallback to text extraction
            fallback_vals = _extract_text_only_values(all_text)
            context_parts.append(f"[Fallback text values: {fallback_vals}]")

    # ── Layer 2: Retrieved text chunks from Weaviate ──────────────────────────
    # Used for semantic context (clinical notes, radiology reports, guidelines)
    # NOT for numeric extraction — that's Layer 1's job
    patient_text_chunks   = [c for c in retrieved if c.get("doc_type") in
                              ("clinical_note", "radiology") and c.get("modality") == "text"]
    guideline_chunks      = [c for c in retrieved if c.get("doc_type") == "guideline"]

    if patient_text_chunks:
        context_parts.append("\n=== CLINICAL NOTES (narrative context) ===")
        for chunk in patient_text_chunks[:4]:
            context_parts.append(f"[{chunk.get('source')}]\n{chunk['content'][:600]}")
        data_sources.append("clinical notes")

    if guideline_chunks:
        context_parts.append("\n=== RELEVANT GUIDELINE SECTIONS ===")
        for chunk in guideline_chunks[:3]:
            context_parts.append(f"[{chunk.get('source')}]\n{chunk['content'][:600]}")
        data_sources.append("guidelines")

    patient_context = "\n\n".join(context_parts) if context_parts else "No patient context available."

    # Build structured alert summary for trace
    alert_names = []
    if structured_summary:
        alert_names = [a["parameter"] for a in structured_summary["all_alerts"] if a.get("crossed")]

    trace.append({
        "node"  : "cross_referencer",
        "action": (
            f"{alert_count} threshold alert(s) from structured XLSX data"
            if alert_count else "No threshold alerts — patient values within normal ranges"
        ),
        "detail": (
            f"Data sources: {', '.join(data_sources)}. "
            f"Alerts: {alert_names or 'none'}. "
            f"Method: direct Excel column comparison (no regex on numeric data). "
            f"FiO2 from notes: {text_vals.get('FiO2') if patient_id else 'N/A'}."
            if patient_id else "No patient selected."
        ),
    })

    return {
        **state,
        "patient_context": patient_context,
        "structured_data": structured_summary,
        "reasoning_trace": trace,
    }