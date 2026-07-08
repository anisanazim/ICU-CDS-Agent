"""
state.py
--------
Defines the AgentState TypedDict that flows through every LangGraph node.
All 6 nodes read from and write to this shared state object.
"""

from typing import TypedDict, Annotated, Literal
from langchain_core.messages import BaseMessage
import operator


class AgentState(TypedDict):
    """
    Shared state that flows through the LangGraph reasoning graph.
    
    Fields set progressively as the agent moves through nodes:
      query_router       -> query_type, patient_id_in_query
      retriever          -> retrieved_chunks, retrieval_scores
      cross_referencer   -> patient_context (if patient query)
      web_search         -> web_results (if triggered)
      confidence_scorer  -> confidence_level, confidence_score, escalation_flag
      response_generator -> response, citations, reasoning_trace
    """
    # --- Inputs (set at graph entry) ---
    query          : str               # raw user query
    session_id     : str               # conversation session identifier
    patient_id     : str | None        # selected patient for this session

    # --- Conversation memory (accumulated via operator.add) ---
    messages       : Annotated[list[BaseMessage], operator.add]

    # --- Node 1: query_router outputs ---
    query_type     : Literal[
        "guideline_lookup",    # query about clinical protocols
        "patient_specific",    # query about this patient's data
        "hybrid",              # needs both guideline + patient data
    ] | None
    needs_web_search: bool     # flag to trigger web search node

    # --- Node 2: retriever outputs ---
    retrieved_chunks: list[dict]   # list of {content, source, score, ...}
    retrieval_scores: list[float]  # hybrid scores per chunk

    # --- Node 3: cross_referencer outputs ---
    patient_context : str | None   # structured patient summary from records

    # --- Node 4: web_search outputs ---
    web_results     : list[dict]   # [{title, snippet, url}, ...]

    # --- Node 5: confidence_scorer outputs ---
    confidence_score: float        # composite 0.0 - 1.0
    confidence_level: Literal["HIGH", "MODERATE", "LOW"] | None
    escalation_flag : bool         # True if human review recommended
    confidence_reasoning: str      # brief explanation of score

    # --- Node 6: response_generator outputs ---
    response        : str          # final LLM-generated answer
    citations       : list[dict]   # [{source, doc_type, excerpt, score}]
    reasoning_trace : list[dict]   # [{node, action, detail}] for UI display
