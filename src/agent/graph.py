"""
graph.py
--------
LangGraph StateGraph definition for the ICU CDS-Agent.

Graph topology:
                    ┌─────────────────────────┐
                    │      query_router       │  Node 1
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │        retriever        │  Node 2
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │    cross_referencer     │  Node 3
                    └────────────┬────────────┘
                                 │
              ┌──────────────────▼──────────────────┐
              │  needs_web_search?                   │
              │  yes -> web_search   no -> skip      │
              └──────────────────┬──────────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │    confidence_scorer    │  Node 5
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │    response_generator   │  Node 6
                    └─────────────────────────┘

Memory: LangGraph MemorySaver persists conversation state per session_id.
"""

import logging
import os
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from src.agent.state import AgentState
from src.agent.nodes.query_router     import query_router
from src.agent.nodes.retriever        import retriever
from src.agent.nodes.cross_referencer import cross_referencer
from src.agent.nodes.web_search       import web_search
from src.agent.nodes.confidence_scorer import confidence_scorer
from src.agent.nodes.response_generator import response_generator

logger = logging.getLogger(__name__)

# Module-level memory saver (shared across all sessions)
_memory = MemorySaver()
_compiled_graph = None


def _should_web_search(state: AgentState) -> str:
    """
    Conditional edge: routes to web_search node if needs_web_search is True,
    otherwise skips directly to response_generator.
    """
    if state.get("needs_web_search", False):
        return "web_search"
    return "response_generator"


def build_graph() -> StateGraph:
    """
    Constructs and compiles the LangGraph StateGraph.
    Returns a compiled graph ready for invocation.
    """
    workflow = StateGraph(AgentState)

    # --- Register nodes ---
    workflow.add_node("query_router",      query_router)
    workflow.add_node("retriever",         retriever)
    workflow.add_node("cross_referencer",  cross_referencer)
    workflow.add_node("web_search",        web_search)
    workflow.add_node("confidence_scorer", confidence_scorer)
    workflow.add_node("response_generator", response_generator)

    # --- Define edges ---
    workflow.set_entry_point("query_router")

    workflow.add_edge("query_router",     "retriever")
    workflow.add_edge("retriever",        "cross_referencer")

    # Conditional edge after cross_referencer — web search optional
    workflow.add_conditional_edges(
        "cross_referencer",
        _should_web_search,
        {
            "web_search"        : "web_search",
            "response_generator": "confidence_scorer",
        },
    )

    workflow.add_edge("web_search",         "confidence_scorer")
    workflow.add_edge("confidence_scorer",  "response_generator")
    workflow.add_edge("response_generator", END)

    return workflow


def get_compiled_graph():
    """
    Returns the compiled graph (singleton — compiled once per process).
    Uses MemorySaver for short-term session memory.
    """
    global _compiled_graph
    if _compiled_graph is None:
        graph = build_graph()
        _compiled_graph = graph.compile(checkpointer=_memory)
        logger.info("LangGraph compiled successfully")
    return _compiled_graph


def run_agent(
    query: str,
    session_id: str,
    patient_id: str | None = None,
) -> dict:
    """
    Primary entry point for running the agent.

    Args:
        query      : user's clinical question
        session_id : unique session identifier (for memory continuity)
        patient_id : selected patient ID (P001-P005) or None

    Returns:
        dict with keys:
          - response        : final formatted response string
          - confidence_level: HIGH | MODERATE | LOW
          - confidence_score: float 0.0-1.0
          - escalation_flag : bool
          - citations       : list of source dicts
          - reasoning_trace : list of node trace dicts
    """
    graph = get_compiled_graph()

    # Initial state — messages list seeded empty (memory fills it from checkpoint)
    initial_state: AgentState = {
        "query"              : query,
        "session_id"         : session_id,
        "patient_id"         : patient_id,
        "messages"           : [],
        "query_type"         : None,
        "needs_web_search"   : False,
        "retrieved_chunks"   : [],
        "retrieval_scores"   : [],
        "patient_context"    : None,
        "web_results"        : [],
        "confidence_score"   : 0.5,
        "confidence_level"   : None,
        "escalation_flag"    : False,
        "confidence_reasoning": "",
        "response"           : "",
        "citations"          : [],
        "reasoning_trace"    : [],
    }

    # LangGraph config: thread_id maps to session memory
    config = {"configurable": {"thread_id": session_id}}

    try:
        final_state = graph.invoke(initial_state, config=config)
    except Exception as e:
        logger.error(f"Graph invocation error: {e}", exc_info=True)
        return {
            "response"        : f"Agent error: {e}. Please try again.",
            "confidence_level": "LOW",
            "confidence_score": 0.0,
            "escalation_flag" : True,
            "citations"       : [],
            "reasoning_trace" : [{"node": "error", "action": str(e), "detail": ""}],
        }

    return {
        "response"        : final_state.get("response", ""),
        "confidence_level": final_state.get("confidence_level", "LOW"),
        "confidence_score": final_state.get("confidence_score", 0.0),
        "escalation_flag" : final_state.get("escalation_flag", False),
        "citations"       : final_state.get("citations", []),
        "reasoning_trace" : final_state.get("reasoning_trace", []),
    }
