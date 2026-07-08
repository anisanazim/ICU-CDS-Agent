"""
memory/structured_store.py
--------------------------
Direct structured data access layer for ICU patient XLSX files.

WHY THIS EXISTS:
  The RAG pipeline converts XLSX → narrative text → Weaviate embeddings.
  That is correct for semantic search ("find chunks about vasopressors").
  But for clinical threshold alerting, we should NEVER parse text with regex
  when we have exact structured columns available.

  This module reads XLSX files directly with pandas and returns:
    - Exact column values (MAP_mmHg, Lactate_mmol/L, SpO2_%, etc.)
    - Computed statistics (min, max, mean, trend)
    - Threshold alerts from direct column comparison (no regex)
    - P/F ratio computed from PaO2 + FiO2 columns

USAGE in cross_referencer.py:
    from src.memory.structured_store import get_patient_structured_summary
    summary = get_patient_structured_summary("P002", data_dir="data_source")
    # returns exact values, alerts, trends — no regex involved
"""

import logging
from pathlib import Path
from functools import lru_cache

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column name maps — tolerant matching handles minor naming variations
# ---------------------------------------------------------------------------

VITALS_COL_MAP = {
    "timestamp"  : ["Timestamp", "timestamp", "Time"],
    "icu_hour"   : ["ICU_Hour", "Hour"],
    "hr"         : ["HR_bpm", "HR", "Heart_Rate"],
    "sbp"        : ["SBP_mmHg", "SBP", "Systolic_BP"],
    "dbp"        : ["DBP_mmHg", "DBP", "Diastolic_BP"],
    "map"        : ["MAP_mmHg", "MAP", "Mean_Arterial_Pressure"],
    "spo2"       : ["SpO2_%", "SpO2", "Oxygen_Saturation"],
    "rr"         : ["RR_bpm", "RR", "Respiratory_Rate"],
    "temp"       : ["Temp_C", "Temperature"],
    "vasopressor": ["Vasopressor_mcg_kg_min", "Vasopressor", "Norepi_dose"],
}

LABS_COL_MAP = {
    "icu_day"    : ["ICU_Day", "Day"],
    "wbc"        : ["WBC_K/uL", "WBC"],
    "hgb"        : ["Hgb_g/dL", "Hgb", "Hemoglobin"],
    "platelets"  : ["Platelets_K/uL", "Platelets", "Plt"],
    "creatinine" : ["Creatinine_mg/dL", "Creatinine", "Cr"],
    "bun"        : ["BUN_mg/dL", "BUN"],
    "sodium"     : ["Sodium_mEq/L", "Sodium", "Na"],
    "potassium"  : ["Potassium_mEq/L", "Potassium", "K"],
    "lactate"    : ["Lactate_mmol/L", "Lactate"],
    "troponin"   : ["Troponin_ng/mL", "Troponin"],
    "procalcitonin": ["Procalcitonin_ng/mL", "Procalcitonin", "PCT"],
    "crp"        : ["CRP_mg/L", "CRP"],
    "ph"         : ["pH", "ph"],
    "paco2"      : ["PaCO2_mmHg", "PaCO2", "paco2"],
    "pao2"       : ["PaO2_mmHg", "PaO2", "pao2"],
    "hco3"       : ["HCO3_mEq/L", "HCO3"],
    "sofa"       : ["SOFA_Score", "SOFA"],
}

# Clinical thresholds — direct column comparison, no regex
THRESHOLDS = {
    # key: (friendly_name, direction, threshold, unit, guideline_ref)
    "map"        : ("MAP",          "below",  65.0,  "mmHg",      "Sepsis/ARDS: MAP target >=65 mmHg"),
    "spo2"       : ("SpO2",         "below",  92.0,  "%",         "ARDS: SpO2 target 92-96%"),
    "hr"         : ("Heart Rate",   "above", 130.0,  "bpm",       "Tachycardia: HR >130 bpm"),
    "vasopressor": ("Vasopressor",  "above",   0.0,  "mcg/kg/min","Any vasopressor use"),
    "lactate"    : ("Lactate",      "above",   2.0,  "mmol/L",    "Septic shock: lactate >2 mmol/L"),
    "creatinine" : ("Creatinine",   "above",   3.0,  "mg/dL",     "AKI Stage 3: Cr >=3x baseline"),
    "potassium"  : ("Potassium",    "above",   6.5,  "mEq/L",     "RRT indication: K+ >6.5 mEq/L"),
    "sofa"       : ("SOFA Score",   "above",  10.0,  "points",    "SOFA >=10: high mortality risk"),
    "pao2"       : ("PaO2",         "below",  60.0,  "mmHg",      "Hypoxemia: PaO2 <60 mmHg"),
    "wbc"        : ("WBC",          "above",  12.0,  "K/uL",      "Sepsis: WBC >12 K/uL"),
    "procalcitonin": ("PCT",        "above",   0.5,  "ng/mL",     "Bacterial infection: PCT >0.5"),
    "ph"         : ("pH",           "below",   7.25, "",          "Acidosis: pH <7.25"),
}


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Finds first matching column name from a list of candidates."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _resolve_cols(df: pd.DataFrame, col_map: dict) -> dict[str, str | None]:
    """Returns {logical_name: actual_column_name} for a DataFrame."""
    return {k: _find_col(df, candidates) for k, candidates in col_map.items()}


# ---------------------------------------------------------------------------
# Excel loading (cached per patient per session)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=20)
def _load_patient_xlsx(xlsx_path: str) -> dict[str, pd.DataFrame]:
    """
    Loads all sheets from a patient XLSX file.
    Cached so the file is only read once per process.
    Returns {sheet_name: DataFrame}.
    """
    try:
        sheets = {}
        with pd.ExcelFile(xlsx_path) as xl:
            for sheet in xl.sheet_names:
                df = xl.parse(sheet)
                sheets[sheet] = df
        return sheets
    except Exception as e:
        logger.error(f"Failed to load {xlsx_path}: {e}")
        return {}


def _get_patient_xlsx_path(patient_id: str, data_dir: str | Path) -> Path | None:
    """Locates the patient XLSX file in data_source/other/."""
    data_path = Path(data_dir)
    # Search all subdirs for patient XLSX
    for candidate in data_path.rglob("*.xlsx"):
        if patient_id.lower() in candidate.name.lower():
            return candidate
    return None


# ---------------------------------------------------------------------------
# Vitals analysis
# ---------------------------------------------------------------------------

def _analyze_vitals(df: pd.DataFrame, patient_id: str) -> dict:
    """
    Reads vitals DataFrame and returns exact statistical summaries
    and threshold alerts — no regex, direct column access.
    """
    cols = _resolve_cols(df, VITALS_COL_MAP)
    result = {"patient_id": patient_id, "source": "vitals_xlsx", "metrics": {}, "alerts": []}

    for key, col_name in cols.items():
        if col_name is None or key in ("timestamp", "icu_hour"):
            continue
        series = df[col_name].dropna()
        if series.empty:
            continue
        try:
            vals = series.astype(float)
            result["metrics"][key] = {
                "min"   : round(float(vals.min()),  3),
                "max"   : round(float(vals.max()),  3),
                "mean"  : round(float(vals.mean()), 3),
                "latest": round(float(vals.iloc[-1]), 3),
                "first" : round(float(vals.iloc[0]),  3),
                "unit"  : VITALS_COL_MAP[key][0].split("_")[-1] if "_" in VITALS_COL_MAP[key][0] else "",
            }
        except (ValueError, TypeError):
            continue

    # Direct threshold checks — no regex
    for key, (name, direction, threshold, unit, ref) in THRESHOLDS.items():
        if key not in result["metrics"]:
            continue
        m = result["metrics"][key]
        worst = m["min"] if direction == "below" else m["max"]
        crossed = (direction == "below" and worst < threshold) or \
                  (direction == "above" and worst > threshold)
        if crossed or key == "vasopressor":   # always report vasopressor status
            result["alerts"].append({
                "parameter": name,
                "worst"    : worst,
                "mean"     : m["mean"],
                "latest"   : m["latest"],
                "unit"     : unit,
                "threshold": threshold,
                "crossed"  : crossed,
                "direction": direction,
                "guideline": ref,
            })

    return result


# ---------------------------------------------------------------------------
# Labs analysis
# ---------------------------------------------------------------------------

def _analyze_labs(df: pd.DataFrame, patient_id: str) -> dict:
    """
    Reads labs DataFrame, computes trends per ICU day,
    and evaluates clinical thresholds directly.
    """
    cols   = _resolve_cols(df, LABS_COL_MAP)
    result = {"patient_id": patient_id, "source": "labs_xlsx", "metrics": {}, "alerts": [], "pf_ratio": None}

    for key, col_name in cols.items():
        if col_name is None or key in ("icu_day",):
            continue
        series = df[col_name].dropna()
        if series.empty:
            continue
        try:
            vals = series.astype(float)
            result["metrics"][key] = {
                "min"   : round(float(vals.min()),  3),
                "max"   : round(float(vals.max()),  3),
                "mean"  : round(float(vals.mean()), 3),
                "latest": round(float(vals.iloc[-1]), 3),
                "first" : round(float(vals.iloc[0]),  3),
                "trend" : _trend_shape(vals.tolist()),
                "all"   : [round(v, 2) for v in vals.tolist()],
            }
        except (ValueError, TypeError):
            continue

    # Direct threshold checks
    for key, (name, direction, threshold, unit, ref) in THRESHOLDS.items():
        if key not in result["metrics"]:
            continue
        m     = result["metrics"][key]
        worst = m["min"] if direction == "below" else m["max"]
        crossed = (direction == "below" and worst < threshold) or \
                  (direction == "above" and worst > threshold)
        if crossed:
            result["alerts"].append({
                "parameter": name,
                "worst"    : worst,
                "latest"   : m["latest"],
                "trend"    : m.get("trend", ""),
                "all"      : m.get("all", []),
                "unit"     : unit,
                "threshold": threshold,
                "crossed"  : True,
                "direction": direction,
                "guideline": ref,
            })

    # Compute P/F ratio if PaO2 available
    # FiO2 lives in the nursing note, not the labs sheet.
    # We store PaO2 values so cross_referencer can pair them with any FiO2
    # found in other retrieved chunks.
    if "pao2" in result["metrics"]:
        pao2_vals = result["metrics"]["pao2"]["all"]
        result["pao2_values"] = pao2_vals
        result["pao2_worst"]  = min(pao2_vals)
        result["pao2_latest"] = result["metrics"]["pao2"]["latest"]

    return result





def _trend_shape(vals: list[float]) -> str:
    """Returns a simple human-readable shape description for a numeric series."""
    if len(vals) < 3:
        return "stable"

    start = vals[0]
    end = vals[-1]
    downward = end < start
    monotonic = all(a >= b for a, b in zip(vals, vals[1:])) or all(a <= b for a, b in zip(vals, vals[1:]))

    if monotonic:
        return "overall downward trend" if downward else "overall upward trend"

    if downward:
        return "overall downward trend with intermittent fluctuations"
    return "overall upward trend with intermittent fluctuations"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_patient_structured_summary(
    patient_id: str,
    data_dir: str | Path = "data_source",
    fio2_hint: float | None = None,   # if caller extracted FiO2 from notes
) -> dict:
    """
    Returns a complete structured summary of a patient's XLSX data.
    All values come directly from Excel columns — no regex, no narrative text parsing.

    Args:
        patient_id : e.g. "P002"
        data_dir   : root of data_source directory
        fio2_hint  : FiO2 value extracted from nursing note (if available)
                     used to compute P/F ratio

    Returns:
        {
          "patient_id": str,
          "vitals": { "metrics": {...}, "alerts": [...] },
          "labs":   { "metrics": {...}, "alerts": [...], "pao2_values": [...] },
          "pf_ratio": float | None,   # computed if PaO2 + FiO2 both available
          "all_alerts": [...],        # merged + deduplicated alerts
          "formatted_summary": str,   # human-readable block for LLM prompt
        }
    """
    xlsx_path = _get_patient_xlsx_path(patient_id, data_dir)
    if xlsx_path is None:
        logger.warning(f"No XLSX found for patient {patient_id} in {data_dir}")
        return {"patient_id": patient_id, "all_alerts": [], "formatted_summary": "No structured data available."}

    sheets = _load_patient_xlsx(str(xlsx_path))
    if not sheets:
        return {"patient_id": patient_id, "all_alerts": [], "formatted_summary": "XLSX could not be loaded."}

    vitals_result = {}
    labs_result   = {}

    for sheet_name, df in sheets.items():
        logger.info(f"Processing sheet: {sheet_name}")
        sheet_name_lower = sheet_name.lower()
        if "vital" in sheet_name_lower:
            vitals_result = _analyze_vitals(df, patient_id)
        elif "lab" in sheet_name_lower:
            labs_result = _analyze_labs(df, patient_id)

    logger.info(f"Labs metrics keys: {list(labs_result.get('metrics', {}).keys())}")

    # Compute P/F ratio
    pf_ratio = None
    pf_severity = ""
    pao2_worst = labs_result.get("pao2_worst")

    if pao2_worst is not None and fio2_hint is not None and fio2_hint > 0:
        fio2 = fio2_hint / 100.0 if fio2_hint > 1 else fio2_hint
        pf_ratio = round(pao2_worst / fio2, 1)
        if pf_ratio < 100:
            pf_severity = "SEVERE ARDS"
        elif pf_ratio < 200:
            pf_severity = "MODERATE ARDS"
        elif pf_ratio < 300:
            pf_severity = "MILD ARDS"

    # Merge alerts
    all_alerts = vitals_result.get("alerts", []) + labs_result.get("alerts", [])

    # Build formatted summary for LLM context
    summary = _format_structured_summary(
        patient_id, vitals_result, labs_result, pf_ratio, pf_severity, all_alerts
    )

    return {
        "patient_id"       : patient_id,
        "vitals"           : vitals_result,
        "labs"             : labs_result,
        "pf_ratio"         : pf_ratio,
        "pf_severity"      : pf_severity,
        "all_alerts"       : all_alerts,
        "formatted_summary": summary,
    }


def _format_structured_summary(
    patient_id: str,
    vitals: dict,
    labs: dict,
    pf_ratio: float | None,
    pf_severity: str,
    alerts: list[dict],
) -> str:
    """
    Formats the structured data into a clean block for the LLM prompt.
    Values are exact (read from Excel columns), not regex-derived.
    """
    lines = [
        f"=== STRUCTURED PATIENT DATA: {patient_id} ===",
        "(Source: direct Excel column read — exact values, no text parsing)",
        "",
    ]

    # Vitals summary
    vm = vitals.get("metrics", {})
    if vm:
        lines.append("VITALS (72h range | latest):")
        for key, label in [("map","MAP"), ("spo2","SpO2"), ("hr","HR"),
                            ("vasopressor","Vasopressor"), ("rr","RR"), ("temp","Temp")]:
            if key in vm:
                m = vm[key]
                lines.append(
                    f"  {label:<14}: min={m['min']} max={m['max']} "
                    f"mean={m['mean']} latest={m['latest']}"
                )
        lines.append("")

    # Labs summary
    lm = labs.get("metrics", {})
    if lm:
        lines.append("LABS (trend over ICU stay | latest):")
        for key, label in [("lactate","Lactate"), ("creatinine","Creatinine"),
                            ("wbc","WBC"), ("pao2","PaO2"), ("ph","pH"),
                            ("sofa","SOFA"), ("procalcitonin","PCT"),
                            ("potassium","K+")]:
            if key in lm:
                m = lm[key]
                trend = m.get("trend", "stable")
                lines.append(
                    f"  {label:<14}: first={m['first']} -> latest={m['latest']} "
                    f"| {trend} | all={m.get('all', [])[:8]}"
                )
        lines.append("")

    # P/F ratio
    if pf_ratio is not None:
        lines.append(f"P/F RATIO (computed): {pf_ratio} mmHg -> {pf_severity}")
        lines.append(f"  (PaO2 worst={labs.get('pao2_worst')} / FiO2 from nursing note)")
        lines.append("")

    # Alerts block
    if alerts:
        lines.append("!!! CLINICAL THRESHOLD ALERTS (direct column comparison) !!!")
        for a in sorted(alerts, key=lambda x: x["crossed"], reverse=True):
            status = "ALERT" if a["crossed"] else "  OK "
            lines.append(
                f"  [{status}] {a['parameter']:<16}: "
                f"worst={a.get('worst', a.get('latest', 'N/A'))} {a['unit']} "
                f"(threshold {a['direction']} {a['threshold']}) | {a['guideline']}"
            )
    else:
        lines.append("No threshold alerts from structured data.")

    return "\n".join(lines)
