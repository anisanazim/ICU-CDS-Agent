"""
nodes/web_search.py
--------------------
Node 4: Web search fallback using DuckDuckGo (no API key required).

Triggered when:
  - Retriever finds fewer than 3 chunks above the relevance threshold
  - Router classifies query as needing external/real-time information

Uses langchain_community DuckDuckGoSearchRun for zero-config web access.
Results are filtered for medical/clinical relevance before returning.
(Swap to Tavily by changing the tool below — interface is identical.)
"""

import logging
from src.agent.state import AgentState

logger = logging.getLogger(__name__)

# Clinical source credibility hints for result filtering
TRUSTED_DOMAINS = [
    "pubmed", "nih.gov", "nejm", "uptodate", "medscape",
    "mayoclinic", "acpjournals", "cdc.gov", "who.int",
    "jamanetwork", "thelancet", "bmj.com", "mdcalc",
    "surviving sepsis", "criticalcare", "icudelirium",
]


def _is_clinical_result(result: str) -> bool:
    """Heuristic: check if result snippet contains clinical terminology."""
    clinical_terms = [
        "patient", "clinical", "treatment", "study", "trial",
        "guideline", "therapy", "mg", "dose", "hospital", "icu",
        "sepsis", "ventilator", "mortality", "evidence",
    ]
    result_lower = result.lower()
    return any(term in result_lower for term in clinical_terms)


def web_search(state: AgentState) -> AgentState:
    """
    Performs DuckDuckGo web search for queries with insufficient local retrieval.
    Skips if needs_web_search is False.
    """
    trace = state.get("reasoning_trace") or []

    if not state.get("needs_web_search", False):
        trace.append({
            "node"  : "web_search",
            "action": "Skipped",
            "detail": "Local retrieval was sufficient — no web search needed.",
        })
        return {**state, "web_results": [], "reasoning_trace": trace}

    query = state["query"]
    # Append clinical context to improve search relevance
    search_query = f"ICU clinical {query} guidelines evidence"

    logger.info(f"Web search: '{search_query}'")

    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        from langchain_community.utilities import DuckDuckGoSearchAPIWrapper

        wrapper = DuckDuckGoSearchAPIWrapper(max_results=5, region="us-en")
        tool    = DuckDuckGoSearchRun(api_wrapper=wrapper)

        raw_results = tool.invoke(search_query)

        # Parse DuckDuckGo's concatenated result string into individual results
        # DuckDuckGoSearchRun returns a single text block
        web_results = []
        if raw_results and isinstance(raw_results, str):
            # Split on double newlines or numbered list patterns
            snippets = [s.strip() for s in raw_results.split("\n\n") if s.strip()]
            for snippet in snippets[:5]:
                if _is_clinical_result(snippet):
                    web_results.append({
                        "content" : snippet,
                        "source"  : "web_search",
                        "doc_type": "web",
                        "score"   : 0.5,  # default lower trust score for web results
                    })

        logger.info(f"Web search returned {len(web_results)} clinical results")

        trace.append({
            "node"  : "web_search",
            "action": f"Found {len(web_results)} web results",
            "detail": f"Query: '{search_query}'. DuckDuckGo search (no API key). Results filtered for clinical relevance.",
        })

    except ImportError as e:
        logger.warning(f"Web search dependencies unavailable: {e}")
        web_results = []
        trace.append({
            "node"  : "web_search",
            "action": "Unavailable",
            "detail": (
                "Web search dependencies missing/incompatible. "
                "Install with: pip install -U langchain-community ddgs"
            ),
        })
    except Exception as e:
        logger.error(f"Web search error: {e}")
        web_results = []
        trace.append({
            "node"  : "web_search",
            "action": f"Error: {type(e).__name__}",
            "detail": str(e),
        })

    return {
        **state,
        "web_results"    : web_results,
        "reasoning_trace": trace,
    }
