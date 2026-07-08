"""
chunker.py
----------
Temporal-aware text chunker for the ICU CDS-Agent ingestion pipeline.

Strategy per document type:
  - guideline    : recursive character split by section (512 tokens, 64 overlap)
  - clinical_note: split by note section headers (Assessment, Plan, etc.)
  - patient_record (vitals): split by 12-hour time windows
  - patient_record (labs)  : split by week / trend period
  - radiology    : kept as single chunk (short, dense clinical content)

Each chunk inherits all metadata from its parent RawDocument and adds:
  { "chunk_id": str, "chunk_index": int, "total_chunks": int }
"""

import re
import uuid
import logging
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHUNK_SIZE     = 512   # target tokens (approx 1 token ~ 4 chars)
CHUNK_OVERLAP  = 64    # overlap tokens
CHAR_PER_TOKEN = 4     # rough conversion


def _chunk_size_chars():  return CHUNK_SIZE * CHAR_PER_TOKEN      # 2048 chars
def _overlap_chars():     return CHUNK_OVERLAP * CHAR_PER_TOKEN   # 256 chars


# ===========================================================================
# Generic recursive character splitter
# ===========================================================================

def _recursive_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Splits text recursively on paragraph breaks, then sentence breaks,
    then word breaks — keeping chunks below chunk_size characters.
    """
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    # Try splitting on double newline (paragraph)
    for separator in ["\n\n", "\n", ". ", " "]:
        parts = text.split(separator)
        if len(parts) > 1:
            chunks = []
            current = ""
            for part in parts:
                candidate = current + separator + part if current else part
                if len(candidate) > chunk_size and current:
                    chunks.append(current.strip())
                    # Start next chunk with overlap from end of current
                    overlap_text = current[-overlap:] if len(current) > overlap else current
                    current = overlap_text + separator + part
                else:
                    current = candidate
            if current.strip():
                chunks.append(current.strip())
            if all(len(c) <= chunk_size * 1.2 for c in chunks):
                return [c for c in chunks if c.strip()]

    # Hard cut fallback
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start = end - overlap
    return [c for c in chunks if c.strip()]


# ===========================================================================
# Section-aware splitter for clinical notes
# ===========================================================================

_SECTION_HEADERS = re.compile(
    r"(?m)^(?:"
    r"Assessment|Plan|Objective|Subjective|Findings|Impression|"
    r"Hemodynamics|Respiratory|Renal|Medications|Skin|Labs?|"
    r"Interventions?|History|Physical Examination|"
    r"ASSESSMENT|PLAN|FINDINGS|IMPRESSION|HISTORY"
    r")[\s:]+",
    re.IGNORECASE,
)

def _split_by_sections(text: str) -> list[str]:
    """Splits clinical notes on recognized section headers."""
    positions = [m.start() for m in _SECTION_HEADERS.finditer(text)]

    if len(positions) < 2:
        return _recursive_split(text, _chunk_size_chars(), _overlap_chars())

    sections = []
    for i, pos in enumerate(positions):
        end = positions[i + 1] if i + 1 < len(positions) else len(text)
        section_text = text[pos:end].strip()
        if len(section_text) > _chunk_size_chars():
            # Long sections get recursively split
            sections.extend(_recursive_split(section_text, _chunk_size_chars(), _overlap_chars()))
        else:
            sections.append(section_text)

    # Include any preamble before first section header
    if positions[0] > 50:
        preamble = text[:positions[0]].strip()
        sections.insert(0, preamble)

    return [s for s in sections if s.strip()]


# ===========================================================================
# Temporal window splitter for vitals data
# ===========================================================================

_HOURLY_LINE = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:")

def _split_vitals_by_window(text: str, window_hours: int = 12) -> list[str]:
    """
    Splits vitals narrative into 12-hour windows.
    Preserves the summary header in every chunk for context.
    """
    lines = text.split("\n")
    header_lines = []
    data_lines = []

    # Separate header summary from hourly rows
    in_data = False
    for line in lines:
        if _HOURLY_LINE.search(line) or line.strip().startswith("ICU Day"):
            in_data = True
        if in_data:
            data_lines.append(line)
        else:
            header_lines.append(line)

    header = "\n".join(header_lines)

    if not data_lines:
        return _recursive_split(text, _chunk_size_chars(), _overlap_chars())

    # Group into windows
    chunks = []
    for i in range(0, len(data_lines), window_hours):
        window = data_lines[i:i + window_hours]
        window_start = i + 1
        window_end = min(i + window_hours, len(data_lines))
        chunk_text = (
            f"{header}\n\n"
            f"[TIME WINDOW: Hours {window_start}-{window_end}]\n"
            + "\n".join(window)
        )
        chunks.append(chunk_text.strip())

    return chunks


# ===========================================================================
# Main chunking function
# ===========================================================================

def chunk_documents(raw_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Takes a list of RawDocument dicts (from loader.py) and returns
    a flat list of Chunk dicts ready for embedding and indexing.

    Each chunk dict:
    {
        "content"     : str,
        "source"      : str,
        "doc_type"    : str,
        "patient_id"  : str | None,
        "modality"    : str,
        "chunk_id"    : str,  # UUID4
        "chunk_index" : int,
        "total_chunks": int,
        "metadata"    : dict,
    }
    """
    all_chunks: list[dict] = []

    for doc in raw_docs:
        doc_type = doc["doc_type"]
        content  = doc["content"]
        modality = doc["modality"]

        # --- Choose splitting strategy ---
        if doc_type == "radiology" or modality == "image":
            # Radiology reports and vision extractions kept whole
            text_chunks = [content]

        elif doc_type == "guideline":
            # Clinical guidelines: recursive split preserving section structure
            text_chunks = _recursive_split(content, _chunk_size_chars(), _overlap_chars())

        elif doc_type == "clinical_note":
            # SOAP/nursing notes: split by clinical sections
            text_chunks = _split_by_sections(content)

        elif doc_type == "patient_record" and modality == "tabular":
            # Check if it's vitals (has hourly timestamps) or labs/meds
            if _HOURLY_LINE.search(content) or "TIME WINDOW" in content or "HOURLY" in content:
                text_chunks = _split_vitals_by_window(content, window_hours=12)
            else:
                # Labs and medications: recursive split
                text_chunks = _recursive_split(content, _chunk_size_chars(), _overlap_chars())

        else:
            # Default: recursive split
            text_chunks = _recursive_split(content, _chunk_size_chars(), _overlap_chars())

        # Filter empty chunks
        text_chunks = [t for t in text_chunks if t.strip() and len(t.strip()) >= 30]

        total = len(text_chunks)
        for idx, chunk_text in enumerate(text_chunks):
            chunk = {
                **doc,  # inherit all parent fields
                "content"     : chunk_text.strip(),
                "chunk_id"    : str(uuid.uuid4()),
                "chunk_index" : idx,
                "total_chunks": total,
            }
            all_chunks.append(chunk)

    logger.info(f"Chunking complete: {len(raw_docs)} docs -> {len(all_chunks)} chunks")
    return all_chunks
