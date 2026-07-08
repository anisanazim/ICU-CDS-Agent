"""
nodes/retriever.py
------------------
Node 2: Hybrid retrieval from Weaviate.

Selects which collections to query based on query_type from the router:
  - guideline_lookup  -> ClinicalGuideline only
  - patient_specific  -> PatientRecord + ClinicalNote (filtered by patient_id)
  - hybrid            -> all three collections

Returns top-k ranked chunks with relevance scores for downstream nodes.

FIX: Per-query-type alpha and MIN_SCORE instead of global values.

WHY:
  Clinical guideline text contains dense abbreviations (PEEP, FiO2, Vt,
  cmH2O, PBW) that produce low embedding scores (0.2-0.4) even when
  highly relevant. A global MIN_SCORE=0.3 was silently dropping the
  lung-protective ventilation chunk that scored 0.243 on a PEEP query.

  Patient narrative text (vitals, notes) reliably scores 0.4-0.7 so
  a stricter threshold is appropriate there.

  alpha controls BM25 vs dense vector balance:
    0.0 = pure BM25 (keyword match)
    0.5 = balanced
    1.0 = pure dense vector
  Clinical abbreviations are exact keywords -> guideline queries benefit
  from BM25-dominant search (alpha=0.25).
"""

import logging
from src.agent.state import AgentState
from src.vector_db.indexer import hybrid_search
from src.vector_db.client import get_client

logger = logging.getLogger(__name__)

TOP_K         = 8   # total results to retrieve per query
WEB_THRESHOLD = 3   # trigger web search if fewer chunks pass threshold

# Per-query-type thresholds — NOT a single global value
# guideline : lower threshold — clinical abbreviations embed poorly (0.2-0.4 is normal)
# patient   : standard threshold — narrative text scores higher
# hybrid    : middle ground
MIN_SCORE = {
    "guideline_lookup" : 0.15,
    "patient_specific" : 0.30,
    "hybrid"           : 0.22,
}

# Per-query-type alpha (BM25 vs dense vector balance)
# guideline : BM25-dominant — exact terms like PEEP, FiO2, tidal volume
# patient   : balanced — narrative text benefits from semantic search
# hybrid    : balanced
ALPHA = {
    "guideline_lookup" : 0.25,
    "patient_specific" : 0.50,
    "hybrid"           : 0.50,
}


def retriever(state: AgentState) -> AgentState:
    """
    Performs hybrid search against Weaviate based on query type and patient context.
    Updates state with retrieved_chunks, retrieval_scores, and may set needs_web_search=True.
    """
    query      = state["query"]
    query_type = state.get("query_type", "hybrid")
    patient_id = state.get("patient_id")

    # Select collections and retrieval parameters based on query classification
    if query_type == "guideline_lookup":
        collections = ["ClinicalGuideline"]
    elif query_type == "patient_specific":
        collections = ["PatientRecord", "ClinicalNote"]
    else:  # hybrid
        collections = ["ClinicalGuideline", "PatientRecord", "ClinicalNote"]

    alpha     = ALPHA.get(query_type, 0.50)
    min_score = MIN_SCORE.get(query_type, 0.22)

    logger.info(
        f"Retrieving from: {collections} | patient_id: {patient_id} | "
        f"alpha={alpha} | min_score={min_score}"
    )

    try:
        client  = get_client()
        results = hybrid_search(
            query=query,
            collection_names=collections,
            patient_id=patient_id,
            top_k=TOP_K,
            alpha=alpha,
            client=client,
        )
        client.close()
    except Exception as e:
        logger.error(f"Weaviate retrieval error: {e}")
        results = []

    # Filter by per-query-type minimum score
    filtered = [r for r in results if r.get("score", 0) >= min_score]
    scores   = [r["score"] for r in filtered]

    # Trigger web search if retrieval is sparse after filtering
    trigger_web = state.get("needs_web_search", False) or len(filtered) < WEB_THRESHOLD

    logger.info(f"Retrieved {len(filtered)} chunks above threshold {min_score}")

    trace = state.get("reasoning_trace") or []
    trace.append({
        "node"  : "retriever",
        "action": f"Retrieved {len(filtered)} chunks from {collections}",
        "detail": (
            f"Hybrid search (alpha={alpha}: "
            f"{'BM25-dominant' if alpha < 0.4 else 'balanced'}). "
            f"Score range: {min(scores, default=0):.2f} - {max(scores, default=0):.2f}. "
            f"Min threshold: {min_score}. "
            f"{'Web search triggered (sparse results).' if trigger_web else 'Sufficient results found.'}"
        ),
    })

    return {
        **state,
        "retrieved_chunks": filtered,
        "retrieval_scores": scores,
        "needs_web_search": trigger_web,
        "reasoning_trace" : trace,
    }