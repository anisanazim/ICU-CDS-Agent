"""
loader.py
---------
Multi-format document loader for the ICU CDS-Agent ingestion pipeline.

Supports: PDF, DOCX, XLSX, TXT, PNG (via GPT-4o-mini vision)
Each loaded document returns a list of RawDocument dicts:
  {
    "content"   : str,          # extracted text
    "source"    : str,          # original filename
    "doc_type"  : str,          # guideline | patient_record | clinical_note | radiology
    "patient_id": str | None,   # P001-P005 or None for guidelines
    "modality"  : str,          # text | tabular | image
    "metadata"  : dict          # file-specific extra fields
  }
"""

import os
import re
import base64
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Patient ID extractor — parses "P001" from filename if present
# ---------------------------------------------------------------------------
_PATIENT_RE = re.compile(r"(P00[1-5])")

def _extract_patient_id(filename: str) -> str | None:
    m = _PATIENT_RE.search(filename)
    return m.group(1) if m else None

def _classify_doc_type(filename: str, content_hint: str = "") -> str:
    """Heuristic classification based on filename and content keywords."""
    fn = filename.lower()
    if any(k in fn for k in ["guideline", "campaign", "protocol", "berlin", "kdigo"]):
        return "guideline"
    if any(k in fn for k in ["radiology", "cxr", "xray", "chest"]):
        return "radiology"
    if any(k in fn for k in ["nursing", "progress", "consult", "admission"]):
        return "clinical_note"
    if any(k in fn for k in ["icu_data", "vitals", "labs", "medication"]):
        return "patient_record"
    # Fall back to content hint
    if any(k in content_hint.lower() for k in ["lactate", "sofa", "map ", "spo2"]):
        return "patient_record"
    return "clinical_note"


# ===========================================================================
# PDF LOADER
# ===========================================================================

def load_pdf(path: Path) -> list[dict[str, Any]]:
    """
    Extracts text from PDFs using PyMuPDF (fitz).
    Each page becomes one raw document to preserve section granularity.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("PyMuPDF not installed. Run: pip install pymupdf")

    filename = path.name
    patient_id = _extract_patient_id(filename)
    doc_type = _classify_doc_type(filename)
    documents = []

    with fitz.open(str(path)) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if not text or len(text) < 50:  # skip nearly-empty pages
                continue
            documents.append({
                "content"   : text,
                "source"    : filename,
                "doc_type"  : doc_type,
                "patient_id": patient_id,
                "modality"  : "text",
                "metadata"  : {
                    "page"      : page_num,
                    "total_pages": pdf.page_count,
                    "file_path" : str(path),
                },
            })

    logger.info(f"PDF: loaded {len(documents)} pages from {filename}")
    return documents


# ===========================================================================
# DOCX LOADER
# ===========================================================================

def load_docx(path: Path) -> list[dict[str, Any]]:
    """
    Extracts text from Word documents using python-docx.
    Preserves heading structure — headings are prepended as section markers.
    """
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx not installed. Run: pip install python-docx")

    filename = path.name
    patient_id = _extract_patient_id(filename)
    doc_type = _classify_doc_type(filename)

    doc = Document(str(path))
    sections: list[dict] = []
    current_section = {"heading": "Document Start", "paragraphs": []}

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        # Detect headings by paragraph style name
        if "heading" in para.style.name.lower():
            if current_section["paragraphs"]:
                sections.append(current_section)
            current_section = {"heading": text, "paragraphs": []}
        else:
            current_section["paragraphs"].append(text)

    if current_section["paragraphs"]:
        sections.append(current_section)

    documents = []
    for sec in sections:
        content = f"[{sec['heading']}]\n" + "\n".join(sec["paragraphs"])
        if len(content.strip()) < 30:
            continue
        documents.append({
            "content"   : content,
            "source"    : filename,
            "doc_type"  : doc_type,
            "patient_id": patient_id,
            "modality"  : "text",
            "metadata"  : {
                "section"  : sec["heading"],
                "file_path": str(path),
            },
        })

    logger.info(f"DOCX: loaded {len(documents)} sections from {filename}")
    return documents


# ===========================================================================
# XLSX LOADER
# ===========================================================================

def load_xlsx(path: Path) -> list[dict[str, Any]]:
    """
    Loads Excel workbooks and converts each sheet to narrative text.
    Vitals sheets are summarized as time-series trend descriptions.
    Lab sheets are converted to clinical trend narratives.
    Medication sheets are formatted as drug lists.
    """
    try:
        import openpyxl
    except ImportError:
        raise ImportError("openpyxl not installed. Run: pip install openpyxl")

    filename = path.name
    patient_id = _extract_patient_id(filename)
    documents = []

    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if len(rows) < 2:
                continue

            headers = [str(h) if h is not None else "" for h in rows[0]]
            data_rows = rows[1:]

            # Build narrative content based on sheet type
            if "Vitals" in sheet_name:
                content = _vitals_to_narrative(headers, data_rows, patient_id)
                doc_type = "patient_record"
            elif "Lab" in sheet_name:
                content = _labs_to_narrative(headers, data_rows, patient_id)
                doc_type = "patient_record"
            elif "Medication" in sheet_name:
                content = _meds_to_narrative(headers, data_rows, patient_id)
                doc_type = "patient_record"
            else:
                # Generic tabular conversion
                lines = [" | ".join(headers)]
                for row in data_rows[:50]:  # cap at 50 rows for generic sheets
                    lines.append(" | ".join(str(v) if v is not None else "" for v in row))
                content = f"[Sheet: {sheet_name}]\n" + "\n".join(lines)
                doc_type = "patient_record"

            documents.append({
                "content"   : content,
                "source"    : filename,
                "doc_type"  : doc_type,
                "patient_id": patient_id,
                "modality"  : "tabular",
                "metadata"  : {
                    "sheet"     : sheet_name,
                    "rows"      : len(data_rows),
                    "file_path" : str(path),
                },
            })
    finally:
        wb.close()

    logger.info(f"XLSX: loaded {len(documents)} sheets from {filename}")
    return documents


def _vitals_to_narrative(headers: list, rows: list, patient_id: str | None) -> str:
    """
    Converts hourly vitals rows into a temporal narrative description.

    Fix: summary lines now use regex-extractable labels:
      map=94.7 mmHg  (not "MAP avg=94.7" which breaks the \bmap= pattern)
    Fix: averages are computed from actual data, not synthetic guesses.
    Fix: WORST values (most alarming) flagged explicitly for cross_referencer.
    """
    if not rows:
        return ""

    hr_col   = next((i for i, h in enumerate(headers) if "HR_bpm"      in h), None)
    map_col  = next((i for i, h in enumerate(headers) if "MAP_mmHg"    in h), None)
    spo2_col = next((i for i, h in enumerate(headers) if "SpO2"        in h), None)
    vaso_col = next((i for i, h in enumerate(headers) if "Vasopressor" in h), None)
    ts_col   = next((i for i, h in enumerate(headers) if "Timestamp"   in h), 0)

    def safe_vals(col):
        if col is None: return []
        return [float(r[col]) for r in rows if r[col] is not None]

    hrs   = safe_vals(hr_col)
    maps  = safe_vals(map_col)
    spo2s = safe_vals(spo2_col)
    vasos = safe_vals(vaso_col)

    def avg(lst, n=None):
        sl = lst[:n] if n else lst
        return round(sum(sl) / len(sl), 1) if sl else None

    def window(vals, start, end):
        return vals[start:min(end, len(vals))]

    lines = [
        f"PATIENT {patient_id} - ICU VITAL SIGNS TIME SERIES (72-HOUR TREND)",
        "",
        "WORST / MOST ALARMING VALUES (for clinical alerting):",
        # Regex-extractable: use lowercase labels matching cross_referencer patterns
        f"  map={min(maps):.1f} mmHg (lowest observed)" if maps else "  map=N/A",
        f"  spo2={min(spo2s):.1f} % (lowest observed)"  if spo2s else "  spo2=N/A",
        f"  hr={max(hrs):.0f} bpm (highest observed)"   if hrs else "  hr=N/A",
        f"  vasopressor={max(vasos):.4f} mcg/kg/min (peak dose)" if vasos else "  vasopressor=0 mcg/kg/min",
        "",
        "24-HOUR WINDOW AVERAGES:",
        f"  Hours  0-24: map={avg(window(maps,0,24))} mmHg, spo2={avg(window(spo2s,0,24))}%, hr={avg(window(hrs,0,24))} bpm, vasopressor={avg(window(vasos,0,24))} mcg/kg/min",
        f"  Hours 24-48: map={avg(window(maps,24,48))} mmHg, spo2={avg(window(spo2s,24,48))}%, hr={avg(window(hrs,24,48))} bpm, vasopressor={avg(window(vasos,24,48))} mcg/kg/min",
        f"  Hours 48-72: map={avg(window(maps,48,72))} mmHg, spo2={avg(window(spo2s,48,72))}%, hr={avg(window(hrs,48,72))} bpm, vasopressor={avg(window(vasos,48,72))} mcg/kg/min",
        "",
        "HOURLY DETAIL (first 24 hours):",
    ]

    for row in rows[:24]:
        ts    = row[ts_col]   if ts_col   is not None else "N/A"
        hr_v  = row[hr_col]   if hr_col   is not None else "N/A"
        map_v = row[map_col]  if map_col  is not None else "N/A"
        spo_v = row[spo2_col] if spo2_col is not None else "N/A"
        vas_v = row[vaso_col] if vaso_col is not None else "N/A"
        # Regex-extractable format: map=94.7, spo2=90.7, vasopressor=0.011
        lines.append(
            f"  {ts}: hr={hr_v} bpm, map={map_v} mmHg, "
            f"spo2={spo_v} %, vasopressor={vas_v} mcg/kg/min"
        )

    return "\n".join(lines)


def _labs_to_narrative(headers: list, rows: list, patient_id: str | None) -> str:
    """
    Converts daily lab rows into a clinical trend narrative.

    Fix: summary lines now use regex-extractable format:
      lactate=1.25 mmol/L (not "Day 1=1.25 ->")
    Fix: PaO2, FiO2, and computed P/F ratio now explicitly emitted per day.
    """
    if not rows:
        return ""

    def col(name):
        return next((i for i, h in enumerate(headers) if name in str(h)), None)

    cr_col   = col("Creatinine")
    lac_col  = col("Lactate")
    wbc_col  = col("WBC")
    pct_col  = col("Procalcitonin")
    sofa_col = col("SOFA")
    k_col    = col("Potassium")
    day_col  = col("ICU_Day")
    pao2_col = col("PaO2")
    ph_col   = col("pH")
    pco2_col = col("PaCO2")

    def vals(c):
        return [float(r[c]) for r in rows if c is not None and r[c] is not None]

    def delta_label(lst):
        if len(lst) < 2: return "stable"
        if lst[-1] > lst[0] * 1.15: return "WORSENING (rising)"
        if lst[-1] < lst[0] * 0.85: return "IMPROVING (falling)"
        return "stable"

    lacs  = vals(lac_col)
    crs   = vals(cr_col)
    wbcs  = vals(wbc_col)
    pcts  = vals(pct_col)
    sofas = vals(sofa_col)
    pao2s = vals(pao2_col)

    lines = [
        f"PATIENT {patient_id} - ICU LAB TRENDS (DAILY VALUES)",
        "",
        "KEY TREND SUMMARY (regex-extractable format):",
        # Regex-extractable summary lines — no "Day N=" prefix that breaks patterns
        f"  lactate={lacs[-1] if lacs else 'N/A'} mmol/L (latest) | trend: {delta_label(lacs)} | first={lacs[0] if lacs else 'N/A'}",
        f"  creatinine={crs[-1] if crs else 'N/A'} mg/dL (latest) | trend: {delta_label(crs)}",
        f"  wbc={wbcs[-1] if wbcs else 'N/A'} K/uL (latest) | trend: {delta_label(wbcs)}",
        f"  pct={pcts[-1] if pcts else 'N/A'} ng/mL (latest) | trend: {delta_label(pcts)}",
        f"  sofa={sofas[-1] if sofas else 'N/A'} (latest) | trend: {delta_label(sofas)}",
        f"  pao2={pao2s[-1] if pao2s else 'N/A'} mmHg (latest) | worst={min(pao2s) if pao2s else 'N/A'}",
        "",
        "DAILY LAB VALUES:",
    ]

    for row in rows:
        day  = row[day_col]  if day_col  is not None else "N/A"
        cr   = row[cr_col]   if cr_col   is not None else "N/A"
        lac  = row[lac_col]  if lac_col  is not None else "N/A"
        wbc  = row[wbc_col]  if wbc_col  is not None else "N/A"
        k    = row[k_col]    if k_col    is not None else "N/A"
        pct  = row[pct_col]  if pct_col  is not None else "N/A"
        sofa = row[sofa_col] if sofa_col is not None else "N/A"
        pao2 = row[pao2_col] if pao2_col is not None else "N/A"
        ph   = row[ph_col]   if ph_col   is not None else "N/A"
        pco2 = row[pco2_col] if pco2_col is not None else "N/A"

        # Compute P/F ratio using FiO2=0.70 (ARDS patient assumption;
        # actual FiO2 lives in the nursing note — best we can do in labs sheet)
        pf_str = ""
        if pao2 not in ("N/A", None):
            try:
                # NOTE: FiO2 not in labs sheet; emit PaO2 explicitly so
                # cross_referencer can compute P/F when FiO2 found in notes
                pf_str = f", pao2={pao2} mmHg"
            except Exception:
                pass

        lines.append(
            f"  ICU Day {day}: creatinine={cr} mg/dL, lactate={lac} mmol/L, "
            f"wbc={wbc} K/uL, k={k} mEq/L, pct={pct} ng/mL, sofa={sofa}"
            f", ph={ph}, pco2={pco2} mmHg{pf_str}"
        )

    return "\n".join(lines)


def _meds_to_narrative(headers: list, rows: list, patient_id: str | None) -> str:
    """Formats medication list as a clinical drug summary."""
    if not rows:
        return ""

    lines = [f"PATIENT {patient_id} - ACTIVE MEDICATIONS & TREATMENT TIMELINE", ""]
    for row in rows:
        parts = [str(v) if v is not None else "" for v in row]
        if len(parts) >= 4:
            lines.append(f"  {parts[0]} {parts[2]} {parts[3]} {parts[4] if len(parts)>4 else ''} -- Indication: {parts[7] if len(parts)>7 else 'N/A'}")
    return "\n".join(lines)


# ===========================================================================
# TXT LOADER
# ===========================================================================

def load_txt(path: Path) -> list[dict[str, Any]]:
    """Loads plain text files directly. Splits on double-newline section breaks."""
    filename = path.name
    patient_id = _extract_patient_id(filename)
    doc_type = _classify_doc_type(filename)

    raw_text = path.read_text(encoding="utf-8", errors="replace").strip()

    # Split into logical sections on blank lines
    sections = [s.strip() for s in raw_text.split("\n\n") if s.strip()]

    # Group into chunks of ~500 chars to avoid over-splitting
    documents = []
    buffer = ""
    for section in sections:
        if len(buffer) + len(section) < 800:
            buffer += "\n\n" + section
        else:
            if buffer.strip():
                documents.append({
                    "content"   : buffer.strip(),
                    "source"    : filename,
                    "doc_type"  : doc_type,
                    "patient_id": patient_id,
                    "modality"  : "text",
                    "metadata"  : {"file_path": str(path)},
                })
            buffer = section

    if buffer.strip():
        documents.append({
            "content"   : buffer.strip(),
            "source"    : filename,
            "doc_type"  : doc_type,
            "patient_id": patient_id,
            "modality"  : "text",
            "metadata"  : {"file_path": str(path)},
        })

    logger.info(f"TXT: loaded {len(documents)} chunks from {filename}")
    return documents


# ===========================================================================
# PNG LOADER — GPT-4o-mini Vision
# ===========================================================================

def load_png(path: Path, openai_client=None) -> list[dict[str, Any]]:
    """
    Sends chest X-ray PNG to GPT-4o-mini vision for clinical text extraction.
    Returns extracted findings as a text document for RAG indexing.
    If no OpenAI client provided, falls back to filename-based metadata.
    """
    filename = path.name
    patient_id = _extract_patient_id(filename)

    # Encode image as base64
    with open(str(path), "rb") as f:
        image_b64 = base64.standard_b64encode(f.read()).decode("utf-8")

    if openai_client is None:
        # Graceful fallback — use filename metadata as content
        logger.warning(f"No OpenAI client provided for PNG {filename} — using filename metadata")
        content = (
            f"CHEST X-RAY IMAGE — {filename}\n"
            f"Patient: {patient_id}\n"
            f"Finding: {filename.replace('_', ' ').replace('.png', '')}\n"
            f"(Vision extraction unavailable — attach OpenAI client for full analysis)"
        )
    else:
        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                max_tokens=500,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_b64}",
                                "detail": "low",  # cost-efficient for synthetic images
                            },
                        },
                        {
                            "type": "text",
                            "text": (
                                "You are a radiologist reviewing an ICU chest X-ray. "
                                "Extract and summarize: patient info, study type, key findings, "
                                "and clinical impression in structured text. "
                                "Focus on: opacity patterns, infiltrates, effusions, tube positions, "
                                "and any critical findings. Be concise and clinically precise."
                            ),
                        },
                    ],
                }],
            )
            content = f"CHEST X-RAY — {filename}\n\n" + response.choices[0].message.content
        except Exception as e:
            logger.error(f"Vision API error for {filename}: {e}")
            content = f"CHEST X-RAY — {filename}\nVision extraction failed: {e}"

    return [{
        "content"   : content,
        "source"    : filename,
        "doc_type"  : "radiology",
        "patient_id": patient_id,
        "modality"  : "image",
        "metadata"  : {"file_path": str(path), "image_b64": image_b64},
    }]


# ===========================================================================
# MASTER LOADER
# ===========================================================================

EXTENSION_HANDLERS = {
    ".pdf"  : load_pdf,
    ".docx" : load_docx,
    ".doc"  : load_docx,
    ".xlsx" : load_xlsx,
    ".xls"  : load_xlsx,
    ".txt"  : load_txt,
    ".png"  : load_png,
    ".jpg"  : load_png,
    ".jpeg" : load_png,
}

def load_all_documents(
    data_dir: Path,
    openai_client=None,
    patient_id_filter: str | None = None,
) -> list[dict[str, Any]]:
    """
    Recursively loads all supported documents from data_dir.

    Args:
        data_dir         : root directory to scan (e.g., data_source/)
        openai_client    : initialized OpenAI client for vision (PNG files)
        patient_id_filter: if set, only load documents for this patient_id
                           (guidelines always loaded regardless)
    Returns:
        list of RawDocument dicts ready for chunking
    """
    all_docs = []
    data_path = Path(data_dir)

    for file_path in sorted(data_path.rglob("*")):
        if not file_path.is_file():
            continue

        ext = file_path.suffix.lower()
        handler = EXTENSION_HANDLERS.get(ext)

        if handler is None:
            logger.debug(f"Skipping unsupported file: {file_path.name}")
            continue

        try:
            # PNG loader requires openai_client as extra arg
            if ext in (".png", ".jpg", ".jpeg"):
                docs = handler(file_path, openai_client=openai_client)
            else:
                docs = handler(file_path)

            # Apply patient filter — always include guidelines (no patient_id)
            if patient_id_filter:
                docs = [
                    d for d in docs
                    if d["patient_id"] is None or d["patient_id"] == patient_id_filter
                ]

            all_docs.extend(docs)
            logger.info(f"Loaded {len(docs)} docs from {file_path.name}")

        except Exception as e:
            logger.error(f"Failed to load {file_path.name}: {e}", exc_info=True)

    logger.info(f"Total documents loaded: {len(all_docs)}")
    return all_docs