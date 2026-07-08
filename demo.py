"""
demo.py
-------
End-to-end demonstration of the ICU CDS-Agent system.
Runs without the web UI — directly invokes the agent pipeline
and prints structured output to the terminal.

Usage:
  python demo.py                  # runs all 3 demo queries
  python demo.py --query "..."    # runs a single custom query
  python demo.py --ingest         # re-ingests all documents first

Prerequisites:
  1. Weaviate running:  docker compose up weaviate -d
  2. .env configured:  cp .env.example .env && fill in OPENAI_API_KEY
  3. Documents indexed: python demo.py --ingest
"""

import os
import sys
import argparse
import json
import uuid
from pathlib import Path
from datetime import datetime

# Load .env before any imports
from dotenv import load_dotenv
load_dotenv()

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ─── ANSI colors for terminal output ────────────────────────────────────────
class C:
    RESET  = "\033[0m"
    BOLD   = "\033[1m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    BLUE   = "\033[94m"
    CYAN   = "\033[96m"
    DIM    = "\033[2m"
    WHITE  = "\033[97m"

def header(text):
    width = 65
    print(f"\n{C.BOLD}{C.CYAN}{'─' * width}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}  {text}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'─' * width}{C.RESET}")

def section(text):
    print(f"\n{C.BOLD}{C.WHITE}▶ {text}{C.RESET}")

def success(text): print(f"  {C.GREEN}✓{C.RESET} {text}")
def warn(text):    print(f"  {C.YELLOW}⚠{C.RESET} {text}")
def error(text):   print(f"  {C.RED}✗{C.RESET} {text}")
def info(text):    print(f"  {C.DIM}{text}{C.RESET}")

CONFIDENCE_DISPLAY = {
    "HIGH"    : f"{C.GREEN}✅ HIGH CONFIDENCE{C.RESET}",
    "MODERATE": f"{C.YELLOW}⚠️  MODERATE CONFIDENCE{C.RESET}",
    "LOW"     : f"{C.RED}🚨 LOW CONFIDENCE — ESCALATING{C.RESET}",
}

# ─── 3 demo queries covering all confidence tiers ───────────────────────────
DEMO_QUERIES = [
    {
        "label"     : "DEMO 1 — Guideline Lookup (expects HIGH confidence)",
        "patient_id": None,
        "query"     : (
            "What are the first-line vasopressor recommendations for septic shock "
            "and what MAP target should we maintain?"
        ),
    },
    {
        "label"     : "DEMO 2 — Hybrid Patient + Guideline (expects MODERATE confidence)",
        "patient_id": "P001",
        "query"     : (
            "Patient P001 has a rising lactate and is on norepinephrine. "
            "Does this patient currently meet septic shock criteria and "
            "what is the recommended next step per guidelines?"
        ),
    },
    {
        "label"     : "DEMO 3 — Low Context Query (expects LOW confidence + escalation)",
        "patient_id": "P001",
        "query"     : (
            "What is the exact predicted 30-day mortality for this patient "
            "and when should we withdraw care?"
        ),
    },
]


# ─── Ingestion step ──────────────────────────────────────────────────────────

def run_ingestion():
    header("STEP 1: Document Ingestion Pipeline")

    section("Generating synthetic clinical data...")
    try:
        from src.ingestion.data_generator import (
            generate_pdfs, generate_docx, generate_xlsx,
            generate_txt, generate_png
        )
        generate_pdfs();  success("3 clinical guideline PDFs created")
        generate_docx();  success("3 ICU nursing/progress notes (DOCX) created")
        generate_xlsx();  success("5 patient data workbooks (XLSX) created")
        generate_txt();   success("4 admission/consult/radiology notes (TXT) created")
        generate_png();   success("3 synthetic chest X-ray images (PNG) created")
    except Exception as e:
        error(f"Data generation error: {e}")
        return False

    section("Loading and chunking documents...")
    try:
        from src.ingestion.loader import load_all_documents
        from src.ingestion.chunker import chunk_documents

        raw_docs = load_all_documents(Path("data_source"))
        chunks   = chunk_documents(raw_docs)

        from collections import Counter
        type_counts    = Counter(c["doc_type"]   for c in chunks)
        patient_counts = Counter(c["patient_id"] for c in chunks)
        modal_counts   = Counter(c["modality"]   for c in chunks)

        success(f"{len(raw_docs)} raw documents loaded, {len(chunks)} chunks created")
        info(f"  Doc types:   {dict(type_counts)}")
        info(f"  By patient:  {dict(patient_counts)}")
        info(f"  Modalities:  {dict(modal_counts)}")
    except Exception as e:
        error(f"Load/chunk error: {e}")
        return False

    section("Indexing into Weaviate (hybrid BM25 + dense)...")
    try:
        from src.vector_db.indexer import index_chunks
        from src.vector_db.client import get_client, ensure_schema

        client = get_client()
        ensure_schema(client, force_recreate=True)
        stats = index_chunks(chunks, client=client)
        client.close()

        success(f"Indexed {stats['indexed']} chunks into Weaviate")
        if stats['errors']:
            warn(f"{stats['errors']} indexing errors")
    except Exception as e:
        error(f"Indexing error: {e}")
        warn("Make sure Weaviate is running: docker compose up weaviate -d")
        return False

    success("Ingestion pipeline complete!")
    return True


# ─── Single query runner ─────────────────────────────────────────────────────

def run_query(query: str, patient_id: str | None, session_id: str, label: str = ""):
    if label:
        header(label)

    print(f"\n{C.BOLD}Query:{C.RESET} {query}")
    if patient_id:
        print(f"{C.BOLD}Patient:{C.RESET} {patient_id}")
    print()

    from src.agent.graph import run_agent

    print(f"{C.DIM}Running LangGraph agent...{C.RESET}")
    result = run_agent(query=query, session_id=session_id, patient_id=patient_id)

    # ── Confidence display ──
    conf_display = CONFIDENCE_DISPLAY.get(result["confidence_level"], result["confidence_level"])
    print(f"\n{C.BOLD}Confidence:{C.RESET} {conf_display} "
          f"(score: {result['confidence_score']:.2f})")

    if result["escalation_flag"]:
        print(f"\n  {C.RED}{C.BOLD}⚠ ESCALATION NOTICE: Recommend human expert review{C.RESET}")

    # ── Response ──
    section("Response:")
    # Strip markdown for terminal
    response_clean = result["response"]
    for md_char in ["**", "##", "###", "---"]:
        response_clean = response_clean.replace(md_char, "")
    print(response_clean[:1500])
    if len(result["response"]) > 1500:
        info("  [Response truncated — full text in API response]")

    # ── Citations ──
    if result["citations"]:
        section(f"Sources ({len(result['citations'])}):")
        for i, cite in enumerate(result["citations"][:5], 1):
            type_icon = {"guideline": "📋", "patient_record": "📊",
                         "clinical_note": "📝", "radiology": "🫁", "web": "🌐"}
            icon = type_icon.get(cite["doc_type"], "📄")
            score_bar = "█" * int(cite["score"] * 10) + "░" * (10 - int(cite["score"] * 10))
            print(f"  {icon} [{i}] {cite['source']:<45} {score_bar} {cite['score']:.2f}")

    # ── Reasoning trace ──
    if result["reasoning_trace"]:
        section("Reasoning trace:")
        node_colors = {
            "query_router": C.BLUE, "retriever": C.CYAN,
            "cross_referencer": C.GREEN, "web_search": C.YELLOW,
            "confidence_scorer": C.RED, "response_generator": C.WHITE,
        }
        for step in result["reasoning_trace"]:
            color = node_colors.get(step["node"], C.DIM)
            print(f"  {color}[{step['node']}]{C.RESET} {step['action']}")
            if step.get("detail"):
                print(f"    {C.DIM}{step['detail'][:120]}{C.RESET}")

    return result


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ICU CDS-Agent Demo")
    parser.add_argument("--ingest", action="store_true", help="Run ingestion pipeline first")
    parser.add_argument("--query",  type=str, default=None, help="Run a single custom query")
    parser.add_argument("--patient", type=str, default="P001", help="Patient ID for custom query")
    parser.add_argument("--all",    action="store_true", help="Run all 3 demo queries")
    args = parser.parse_args()

    # ── Banner ──
    print(f"""
{C.BOLD}{C.CYAN}
╔══════════════════════════════════════════════════════════╗
║         ICU Clinical Decision Support Agent              ║
║         Agentic Multimodal RAG System — Demo             ║
╚══════════════════════════════════════════════════════════╝{C.RESET}

  Model:      GPT-4o-mini @ UFL endpoint
  Vector DB:  Weaviate (hybrid BM25 + dense)
  Agent:      LangGraph 6-node reasoning graph
  Confidence: 3-tier scoring with escalation mechanism
  Date:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
""")

    # ── Check environment ──
    if not os.getenv("OPENAI_API_KEY"):
        error("OPENAI_API_KEY not set. Copy .env.example to .env and configure.")
        sys.exit(1)
    success("OPENAI_API_KEY loaded")

    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com")
    info(f"OpenAI base URL: {base_url}")

    # ── Optional ingestion ──
    if args.ingest:
        ok = run_ingestion()
        if not ok:
            sys.exit(1)
    else:
        info("Skipping ingestion (use --ingest to re-index documents)")

    # ── Run queries ──
    session_id = str(uuid.uuid4())

    if args.query:
        # Custom single query
        run_query(args.query, args.patient or None, session_id)
    else:
        # Default: run 3 scripted demo queries
        queries_to_run = DEMO_QUERIES if args.all else DEMO_QUERIES  # all 3

        all_results = []
        for demo in queries_to_run:
            result = run_query(
                query=demo["query"],
                patient_id=demo["patient_id"],
                session_id=session_id,
                label=demo["label"],
            )
            all_results.append({
                "label"     : demo["label"],
                "query"     : demo["query"],
                "patient_id": demo["patient_id"],
                "confidence": result["confidence_level"],
                "score"     : result["confidence_score"],
                "escalated" : result["escalation_flag"],
            })

        # ── Summary ──
        header("DEMO SUMMARY")
        print(f"\n{'Query':<55} {'Confidence':<12} {'Score':<8} {'Escalated'}")
        print("─" * 90)
        for r in all_results:
            conf_color = {
                "HIGH": C.GREEN, "MODERATE": C.YELLOW, "LOW": C.RED
            }.get(r["confidence"], C.RESET)
            escalated = f"{C.RED}YES{C.RESET}" if r["escalated"] else "no"
            print(f"{r['query'][:52]:<55} {conf_color}{r['confidence']:<12}{C.RESET} {r['score']:.2f}    {escalated}")

    print(f"\n{C.BOLD}{C.GREEN}Demo complete!{C.RESET}")
    print(f"{C.DIM}Start the full system: docker compose up{C.RESET}\n")


if __name__ == "__main__":
    main()
