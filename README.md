# 🏥 ICU Clinical Decision Support Agent
### Agentic Multimodal RAG System

An end-to-end **LangGraph-orchestrated, Weaviate-powered, multimodal RAG system** built for ICU clinical decision support. Answers complex clinical questions by reasoning over clinical guidelines, patient records, and radiology reports — with a confidence-scoring and escalation mechanism that mirrors real clinical AI safety requirements.

---

## 🎯 What This System Does

A clinician can ask:
> *"Patient P001 has rising lactate and is hypotensive on norepinephrine — does this meet septic shock criteria?"*

The agent will:
1. **Classify** the query (guideline lookup / patient-specific / hybrid)
2. **Retrieve** relevant chunks from Surviving Sepsis guidelines + patient vitals/notes (hybrid BM25 + dense vector search)
3. **Cross-reference** patient data against clinical thresholds (lactate > 2 mmol/L → septic shock alert)
4. **Score confidence** using a composite 3-signal mechanism
5. **Return** a grounded, cited answer with `✅ High` / `⚠️ Moderate` / `🚨 Low — Escalate` badge

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    REACT CLINICAL UI (Port 3000)             │
│  3-Column Dashboard: Sidebar | Chat | Sources Panel          │
│  Confidence badges · Reasoning trace · Voice input           │
└────────────────────────┬────────────────────────────────────┘
                         │ HTTP / JWT Auth
┌────────────────────────▼────────────────────────────────────┐
│               FASTAPI BACKEND (Port 8000)                    │
│         /chat · /ingest · /history · /patients · /auth       │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                  LANGGRAPH AGENT (6 nodes)                   │
│                                                              │
│  [query_router] → [retriever] → [cross_referencer]           │
│       ↓ (conditional)               ↓                        │
│  [web_search]              [confidence_scorer]               │
│                                     ↓                        │
│                           [response_generator]               │
└──────┬──────────────────────────────────────────────────────┘
       │
┌──────▼──────────────────┐   ┌─────────────────────────────┐
│   WEAVIATE (Port 8080)  │   │     MEMORY LAYER             │
│  Hybrid BM25 + Dense    │   │  Short-term: LangGraph       │
│  ClinicalGuideline      │   │  Long-term:  SQLite          │
│  PatientRecord          │   └─────────────────────────────┘
│  ClinicalNote           │
└─────────────────────────┘
```

---

## 🧠 Key Design Decisions

### Clinical Confidence + Escalation Mechanism
The core differentiator. Three signals are weighted into a composite score:

| Signal | Weight | Description |
|---|---|---|
| Retrieval relevance | 40% | Mean hybrid score of retrieved chunks |
| Source trust | 30% | Guidelines (1.0) > Notes (0.85) > Web (0.55) |
| LLM self-assessment | 30% | Model rates its own confidence on the specific query |

Output: `HIGH (≥0.75)` · `MODERATE (0.50–0.74)` · `LOW (<0.50) → escalation flag`

### Multimodal Ingestion
| File Type | Source | Processing |
|---|---|---|
| PDF | Clinical guidelines (Sepsis, ARDS, AKI) | PyMuPDF page extraction |
| DOCX | Nursing notes, progress notes | python-docx section splitting |
| XLSX | Time-series vitals, lab trends, medication timelines | openpyxl → temporal narrative |
| TXT | Admission notes, consult notes, radiology reports | Section-aware chunking |
| PNG | Synthetic chest X-ray images | GPT-4o-mini vision extraction |

### LangGraph over LangChain AgentExecutor
LangGraph makes the escalation mechanism a **first-class architectural component** — not a prompt trick. Each node is inspectable, the reasoning trace is exported to the UI, and the conditional edge (`needs_web_search`) demonstrates real graph control flow.

---

## 🚀 Quick Start

### Prerequisites
- Docker & Docker Compose
- OpenAI API key (UFL endpoint configured)
- Python 3.12+ (for running demo without Docker)

### Option A: Docker (recommended)

```bash
# 1. Clone and configure
git clone <repo>
cd ICU-CDS-Agent
cp .env.example .env
# Edit .env: add OPENAI_API_KEY and OPENAI_BASE_URL

# 2. Start all services
docker compose up -d

# 3. Run ingestion (first time only)
docker compose exec api python demo.py --ingest

# 4. Open the UI
open http://localhost:3000
```

### Option B: Local Development

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Start Weaviate only
docker compose up weaviate -d

# 3. Configure environment
cp .env.example .env  # then edit with your keys

# 4. Generate synthetic data + ingest
python demo.py --ingest

# 5. Start FastAPI backend
uvicorn src.api.main:app --reload --port 8000

# 6. Start React frontend (separate terminal)
cd frontend
npm install
npm run dev
# Opens at http://localhost:5173
```

### Option C: Terminal Demo (no UI needed)

```bash
python demo.py --ingest        # ingest first
python demo.py                 # run all 3 demo queries
python demo.py --query "What are the septic shock criteria?" --patient P001
```

---

## 📁 Project Structure

```
ICU-CDS-Agent/
├── assets/                         # UI screenshots
├── data_source/
│   ├── pdf/                        # Clinical guideline PDFs (Sepsis, ARDS, AKI)
│   ├── doc/                        # ICU nursing/progress notes (DOCX)
│   ├── csv/                        # (legacy CSV support)
│   ├── txt/                        # Admission, consult, radiology notes
│   └── other/                      # Patient XLSX workbooks + chest X-ray PNGs
├── src/
│   ├── ingestion/
│   │   ├── data_generator.py       # Generates all synthetic clinical data
│   │   ├── loader.py               # Multi-format document loader (PDF/DOCX/XLSX/TXT/PNG)
│   │   └── chunker.py              # Temporal-aware chunker
│   ├── vector_db/
│   │   ├── client.py               # Weaviate schema + connection
│   │   └── indexer.py              # Batch indexer + hybrid_search()
│   ├── agent/
│   │   ├── state.py                # AgentState TypedDict
│   │   ├── graph.py                # LangGraph StateGraph definition
│   │   └── nodes/
│   │       ├── query_router.py     # Node 1: query classification
│   │       ├── retriever.py        # Node 2: hybrid Weaviate search
│   │       ├── cross_referencer.py # Node 3: patient data × guideline thresholds
│   │       ├── web_search.py       # Node 4: DuckDuckGo fallback
│   │       ├── confidence_scorer.py # Node 5: 3-signal confidence + escalation
│   │       └── response_generator.py # Node 6: cited answer + grounding check
│   ├── memory/
│   │   └── long_term.py            # SQLite: users, sessions, conversation history
│   ├── api/
│   │   ├── main.py                 # FastAPI app + all routes
│   │   └── schemas.py              # Pydantic request/response models
│   └── evaluation/
│       └── ragas_eval.py           # RAGAS evaluation (20 QA pairs)
├── frontend/
│   ├── src/
│   │   ├── App.jsx                 # Main React app (3-column dashboard)
│   │   └── App.css                 # Industrial clinical dark theme
│   ├── package.json
│   ├── vite.config.js
│   ├── Dockerfile.frontend
│   └── nginx.conf
├── report/
│   ├── project_report.docx
│   └── eval_results.json           # RAGAS scores (generated after eval run)
├── vector_db/                      # Weaviate data volume
├── demo.py                         # End-to-end terminal demo
├── docker-compose.yml
├── Dockerfile.api
├── requirements.txt
├── .env.example
├── LICENSE
└── README.md
```

---

## 🧪 Running the Evaluation

```bash
# Quick eval (10 questions, ~5 min)
python src/evaluation/ragas_eval.py --n 10

# Full eval (20 questions, ~15 min)
python src/evaluation/ragas_eval.py --n 20
```

Results written to `report/eval_results.json`. Metrics:
- **Faithfulness**: Are claims grounded in retrieved context?
- **Answer Relevancy**: Does the answer address the question?
- **Context Recall**: Does retrieved context cover the ground truth?
- **Confidence Accuracy**: Does the agent's confidence level match expectations?

---

## 🌟 Bonus Features Implemented

| Feature | Implementation |
|---|---|
| LangGraph orchestration | 6-node StateGraph with conditional edges |
| LangSmith tracing | Set `LANGCHAIN_TRACING_V2=true` in `.env` |
| Safety guardrails | Clinical disclaimer on treatment-sensitive queries |
| Hallucination detection | LLM self-grounding check in `response_generator.py` |
| Web search fallback | DuckDuckGo (no API key required) |
| Docker | Full `docker-compose.yml` with Weaviate + API + React |
| RAGAS evaluation | 20 curated QA pairs, 3 metrics |
| Voice input | Web Speech API in React (`VoiceInput` component) |
| Long-term memory | SQLite patient-scoped fact store |
| Multimodal images | GPT-4o-mini vision on chest X-ray PNGs |

---

## 📋 API Reference

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/api/auth/register` | POST | No | Create account |
| `/api/auth/login` | POST | No | Get JWT token |
| `/api/chat` | POST | JWT | Run agent query |
| `/api/ingest` | POST | JWT | Trigger ingestion |
| `/api/history/{id}` | GET | JWT | Session history |
| `/api/patients` | GET | JWT | Available patients |
| `/api/health` | GET | No | Health check |

Interactive Swagger docs: `http://localhost:8000/docs`

---

## ⚕️ Clinical Disclaimer

This system is built for educational and research purposes. All patient data is entirely synthetic. Responses from this system should never be used as the sole basis for clinical decisions. Always verify with current institutional protocols and qualified healthcare professionals.

---

## 📚 References

- Surviving Sepsis Campaign Guidelines 2021 — *Critical Care Medicine*
- ARDS Berlin Definition 2012 — *JAMA*
- KDIGO AKI Clinical Practice Guideline 2012
- PROSEVA Trial (prone positioning) — *NEJM 2013*
- ARDSNet Trial (low tidal volume) — *NEJM 2000*
- LangGraph documentation — *LangChain*
- Weaviate hybrid search — *Weaviate docs*
- RAGAS evaluation framework — *arXiv 2023*
