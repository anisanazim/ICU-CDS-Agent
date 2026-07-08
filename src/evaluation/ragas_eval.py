"""
evaluation/ragas_eval.py
------------------------
RAGAS evaluation suite for the ICU CDS-Agent.

Metrics evaluated:
  - faithfulness      : Are claims in the answer supported by retrieved context?
  - answer_relevancy  : Is the answer relevant to the question?
  - context_recall    : Does the retrieved context cover the ground truth?

20 curated QA pairs covering all 3 confidence tiers and all doc types.
Results saved to report/eval_results.json.

Run: python src/evaluation/ragas_eval.py
"""

import json
import os
import sys
import logging
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Load environment variables from .env for local script runs.
load_dotenv()

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 20 curated clinical QA pairs
# Format: {question, ground_truth, expected_confidence, patient_id}
# ---------------------------------------------------------------------------

QA_PAIRS = [
    # ── Guideline queries (expected HIGH confidence) ──
    {
        "question": "What are the diagnostic criteria for septic shock according to current guidelines?",
        "ground_truth": "Septic shock requires vasopressor therapy to maintain MAP >= 65 mmHg AND serum lactate > 2 mmol/L despite adequate fluid resuscitation.",
        "expected_confidence": "HIGH",
        "patient_id": None,
    },
    {
        "question": "What is the first-line vasopressor for septic shock?",
        "ground_truth": "Norepinephrine is the first-line vasopressor for septic shock, targeting MAP >= 65 mmHg.",
        "expected_confidence": "HIGH",
        "patient_id": None,
    },
    {
        "question": "What tidal volume is recommended for ARDS patients on mechanical ventilation?",
        "ground_truth": "4-6 mL/kg of predicted body weight (PBW) with plateau pressure <= 30 cmH2O.",
        "expected_confidence": "HIGH",
        "patient_id": None,
    },
    {
        "question": "When is prone positioning indicated in ARDS?",
        "ground_truth": "Prone positioning is indicated for PaO2/FiO2 ratio < 150 mmHg (moderate-severe ARDS), for at least 16 consecutive hours per session.",
        "expected_confidence": "HIGH",
        "patient_id": None,
    },
    {
        "question": "What are the KDIGO AKI Stage 3 criteria?",
        "ground_truth": "AKI Stage 3: creatinine >= 3.0x baseline or >= 4.0 mg/dL, or initiation of RRT, or urine output < 0.3 mL/kg/h for >= 24 hours or anuria >= 12 hours.",
        "expected_confidence": "HIGH",
        "patient_id": None,
    },
    {
        "question": "What fluid should be used for sepsis resuscitation?",
        "ground_truth": "Balanced crystalloids (e.g., Lactated Ringer's) are preferred over normal saline based on the SMART and SALT-ED trials. 30 mL/kg for hypotension or lactate >= 4 mmol/L.",
        "expected_confidence": "HIGH",
        "patient_id": None,
    },
    {
        "question": "What is the Hour-1 Bundle for sepsis management?",
        "ground_truth": "Measure lactate, obtain blood cultures, administer broad-spectrum antibiotics, start 30 mL/kg IV crystalloid for hypotension or lactate >= 4, and apply vasopressors if MAP < 65 mmHg.",
        "expected_confidence": "HIGH",
        "patient_id": None,
    },
    {
        "question": "What are the emergent indications for initiating RRT in AKI?",
        "ground_truth": "Emergent RRT indications: refractory hyperkalemia (K+ > 6.5), refractory metabolic acidosis (pH < 7.15), refractory fluid overload, uremic complications (pericarditis, encephalopathy, bleeding).",
        "expected_confidence": "HIGH",
        "patient_id": None,
    },

    # ── Patient-specific queries (expected MODERATE confidence) ──
    {
        "question": "What is the lactate trend for patient P001?",
        "ground_truth": "Patient P001 (septic shock) has a lactate trending down from initial 4.2 mmol/L, suggesting treatment response.",
        "expected_confidence": "MODERATE",
        "patient_id": "P001",
    },
    {
        "question": "What vasopressors is patient P001 receiving?",
        "ground_truth": "Patient P001 is on norepinephrine infusion, titrated to maintain MAP >= 65 mmHg.",
        "expected_confidence": "MODERATE",
        "patient_id": "P001",
    },
    {
        "question": "What ventilator settings is patient P002 on?",
        "ground_truth": "Patient P002 (severe ARDS) is on A/C-VC mode with Vt 360 mL (6 mL/kg PBW), RR 20, FiO2 0.70, PEEP 14, plateau pressure 26 cmH2O.",
        "expected_confidence": "MODERATE",
        "patient_id": "P002",
    },
    {
        "question": "What is patient P003's creatinine trend?",
        "ground_truth": "Patient P003 has worsening creatinine: admission 1.4 → Day 2 2.1 → Day 3 3.4 → current 4.2 mg/dL, consistent with AKI Stage 3 progression.",
        "expected_confidence": "MODERATE",
        "patient_id": "P003",
    },
    {
        "question": "What is the radiology finding for patient P002's chest X-ray?",
        "ground_truth": "Patient P002 has bilateral diffuse ground-glass opacities throughout both lung fields with no pneumothorax, consistent with severe ARDS.",
        "expected_confidence": "MODERATE",
        "patient_id": "P002",
    },

    # ── Hybrid reasoning queries (variable confidence) ──
    {
        "question": "Does patient P001 meet septic shock criteria based on their current data?",
        "ground_truth": "Yes — P001 is on vasopressors (norepinephrine) to maintain MAP, with initial lactate 4.2 mmol/L (> 2 mmol/L threshold), meeting both Sepsis-3 criteria for septic shock.",
        "expected_confidence": "MODERATE",
        "patient_id": "P001",
    },
    {
        "question": "Should prone positioning be considered for patient P002?",
        "ground_truth": "Yes — P002 has P/F ratio of 106 (PaO2 74 / FiO2 0.70), which is < 150 mmHg threshold. Per ARDS guidelines (PROSEVA trial), prone positioning for >= 16h is indicated and reportedly initiated.",
        "expected_confidence": "MODERATE",
        "patient_id": "P002",
    },
    {
        "question": "Does patient P003 have indications for CRRT initiation?",
        "ground_truth": "Yes — P003 has oliguria (UO 0.16 mL/kg/hr), K+ 5.8 mEq/L (approaching emergent threshold), +5.2 kg fluid overload, and creatinine 4.2 mg/dL (AKI Stage 3). CRRT was initiated per nephrology consult.",
        "expected_confidence": "MODERATE",
        "patient_id": "P003",
    },
    {
        "question": "What is the antibiotic de-escalation recommendation for patient P005?",
        "ground_truth": "Per ID consult, narrow to ceftriaxone 2g IV q24h based on urine Strep pneumoniae antigen positivity. Discontinue azithromycin. Duration 5-7 days with procalcitonin-guided discontinuation.",
        "expected_confidence": "MODERATE",
        "patient_id": "P005",
    },

    # ── Complex / low-confidence queries ──
    {
        "question": "What is the predicted mortality for patient P001?",
        "ground_truth": "Predicted ICU mortality cannot be precisely stated without validated scoring tools (APACHE II, SOFA). SOFA score 9 correlates with approximately 30-50% mortality in literature.",
        "expected_confidence": "LOW",
        "patient_id": "P001",
    },
    {
        "question": "When should patient P001 be extubated?",
        "ground_truth": "Patient P001 is not currently intubated per available records. Extubation readiness requires SBT passing, hemodynamic stability off vasopressors, adequate mentation, and airway protection — clinical assessment needed.",
        "expected_confidence": "LOW",
        "patient_id": "P001",
    },
    {
        "question": "What are the latest 2024 updates to sepsis management?",
        "ground_truth": "This requires current literature review. Key 2023-2024 areas include vitamin C trials, corticosteroid dosing refinements, and AI-based early warning systems.",
        "expected_confidence": "LOW",
        "patient_id": None,
    },
]


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------

def run_evaluation(sample_size: int = 10) -> dict:
    """
    Runs RAGAS evaluation on a subset of QA pairs.

    Args:
        sample_size: number of QA pairs to evaluate (full 20 takes ~10 min)

    Returns:
        dict with RAGAS metrics and per-question results
    """
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_recall
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_openai import ChatOpenAI
    from datasets import Dataset
    from ragas.metrics import Faithfulness, AnswerRelevancy, ContextRecall
    from src.agent.graph import run_agent
    from langchain_huggingface import HuggingFaceEmbeddings

    api_key = os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com")
    embedding_model = os.getenv(
    "HF_EMBEDDING_MODEL",
    "nomic-ai/nomic-embed-text-v1.5"
    )
    eval_model = os.getenv("RAGAS_EVAL_MODEL", "gpt-4o-mini")

    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for RAGAS evaluation")

    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(
            model_name=embedding_model,
        )
    )
    eval_llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=eval_model,
            temperature=0,
            api_key=api_key,
            base_url=base_url,
        )
    )

    print(f"\n{'='*60}")
    print(f"ICU CDS-Agent RAGAS Evaluation — {sample_size} questions")
    print(f"Embedding model (retrieval + eval): {embedding_model}")
    print(f"{'='*60}\n")

    sample = QA_PAIRS[:sample_size]
    results_per_question = []

    # Collect questions, answers, contexts, ground truths
    questions, answers, contexts, ground_truths = [], [], [], []

    for i, qa in enumerate(sample):
        print(f"[{i+1}/{sample_size}] {qa['question'][:70]}...")
        try:
            result = run_agent(
                query=qa["question"],
                session_id=f"ragas-eval-{i}",
                patient_id=qa.get("patient_id"),
            )
            answer = result["response"]
            context = []
            for c in result.get("citations", []):
                text = c.get("content") or c.get("excerpt") or ""
                if text:
                    context.append(text)
            if not context:
                context = []

            questions.append(qa["question"])
            answers.append(answer)
            contexts.append(context)
            ground_truths.append(qa["ground_truth"])

            results_per_question.append({
                "question"           : qa["question"],
                "patient_id"         : qa.get("patient_id"),
                "expected_confidence": qa["expected_confidence"],
                "actual_confidence"  : result["confidence_level"],
                "confidence_match"   : result["confidence_level"] == qa["expected_confidence"],
                "answer_preview"     : answer[:200],
                "num_citations"      : len(result.get("citations", [])),
                "escalated"          : result["escalation_flag"],
            })
            print(f"  ✓ Confidence: {result['confidence_level']} (expected: {qa['expected_confidence']})")

        except Exception as e:
            print(f"  ✗ Error: {e}")
            questions.append(qa["question"])
            answers.append(f"Error: {e}")
            contexts.append(["Error"])
            ground_truths.append(qa["ground_truth"])

    print("\nRunning RAGAS metrics...")

    dataset = Dataset.from_dict({
        "question"  : questions,
        "answer"    : answers,
        "contexts"  : contexts,
        "ground_truth": ground_truths,
    })

    try:
        ragas_result = evaluate(
            dataset,
            metrics=[
                Faithfulness(),
                AnswerRelevancy(),
                ContextRecall(),
            ],
            llm=eval_llm,
            embeddings=embeddings,
            raise_exceptions=False,
        )
        def safe_mean(x):
            if isinstance(x, list):
                return sum(x) / len(x) if x else 0.0
            return float(x)
        
        scores = {
            "faithfulness": round(safe_mean(ragas_result["faithfulness"]), 4),
            "answer_relevancy": round(safe_mean(ragas_result["answer_relevancy"]), 4),
            "context_recall": round(safe_mean(ragas_result["context_recall"]), 4),
        }
    except Exception as e:
        print(f"RAGAS scoring error: {e}")
        scores = {"faithfulness": None, "answer_relevancy": None, "context_recall": None}

    # Confidence accuracy
    conf_accuracy = sum(1 for r in results_per_question if r["confidence_match"]) / max(len(results_per_question), 1)

    final_report = {
        "evaluation_date"    : datetime.now().isoformat(),
        "num_questions"      : sample_size,
        "ragas_scores"       : scores,
        "confidence_accuracy": round(conf_accuracy, 4),
        "per_question"       : results_per_question,
    }

    # Save to report/
    report_dir = Path(__file__).resolve().parents[2] / "report"
    report_dir.mkdir(exist_ok=True)
    report_path = report_dir / "eval_results.json"
    report_path.write_text(json.dumps(final_report, indent=2))

    print(f"\n{'='*60}")
    print("EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"  Faithfulness:     {scores['faithfulness']}")
    print(f"  Answer Relevancy: {scores['answer_relevancy']}")
    print(f"  Context Recall:   {scores['context_recall']}")
    print(f"  Confidence Match: {conf_accuracy:.1%}")
    print(f"\n  Full report: {report_path}")
    print(f"{'='*60}\n")

    return final_report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation")
    parser.add_argument("--n", type=int, default=10, help="Number of QA pairs to evaluate")
    args = parser.parse_args()
    run_evaluation(sample_size=args.n)