"""
Generic parser for the HDFC-style synthetic policy PDFs.

The documents all follow the same template:
  1. Scope and Purpose
  2. Eligibility Criteria      <- table of (Parameter, Policy Requirement) rows
  3. Required Documents        <- bullet list
  4. Special Conditions        <- bullet list
  5. Automated Verification Rules <- bullet list ("Param: Pass when ...")
  6. Suggested RAG Metadata    <- table of (Metadata Field, Value) rows, incl. bank/loan_type

This module extracts that structure deterministically (no LLM, no embedding
similarity) using PyMuPDF for text + page numbers. It works page by page so
every extracted item can carry an accurate source page number.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional

import fitz  # PyMuPDF

SECTION_HEADERS = [
    "1. Scope and Purpose",
    "2. Eligibility Criteria",
    "3. Required Documents",
    "4. Special Conditions",
    "5. Automated Verification Rules",
    "6. Suggested RAG Metadata",
]


@dataclass
class PolicyDocument:
    file_path: str
    file_name: str
    pages: List[str] = field(default_factory=list)          # raw text per page (0-indexed)
    full_text: str = ""
    eligibility_rows: List[Dict] = field(default_factory=list)   # [{parameter, requirement, page}]
    required_documents: List[Dict] = field(default_factory=list)  # [{document, page}]
    verification_rules: List[Dict] = field(default_factory=list)  # [{rule_text, page}]
    special_conditions: List[Dict] = field(default_factory=list)
    rag_metadata: Dict[str, str] = field(default_factory=dict)   # bank, loan_type, policy_code, policy_year


def _is_boilerplate(line: str) -> bool:
    """Filters the repeated header/footer text PyMuPDF picks up on every page."""
    if "SYNTHETIC HACKATHON POLICY" in line:
        return True
    if re.fullmatch(r"Page\s*\d+", line.strip()):
        return True
    return False


def _page_of_offset(page_offsets: List[int], offset: int) -> int:
    """Map a character offset in full_text back to a 1-indexed page number."""
    page = 1
    for i, start in enumerate(page_offsets):
        if offset >= start:
            page = i + 1
        else:
            break
    return page


def load_policy_pdf(file_path: str) -> PolicyDocument:
    doc = fitz.open(file_path)
    pages_text = [p.get_text("text") for p in doc]
    doc.close()

    full_text = ""
    page_offsets = []
    for t in pages_text:
        page_offsets.append(len(full_text))
        full_text += t + "\n"

    pd = PolicyDocument(
        file_path=file_path,
        file_name=file_path.split("/")[-1],
        pages=pages_text,
        full_text=full_text,
    )

    _extract_eligibility_table(pd, full_text, page_offsets)
    _extract_bullet_section(pd, full_text, page_offsets, "3. Required Documents",
                             "4. Special Conditions", "required_documents", key_field="document")
    _extract_bullet_section(pd, full_text, page_offsets, "4. Special Conditions",
                             "5. Automated Verification Rules", "special_conditions", key_field="text")
    _extract_bullet_section(pd, full_text, page_offsets, "5. Automated Verification Rules",
                             "6. Suggested RAG Metadata", "verification_rules", key_field="rule_text")
    _extract_rag_metadata(pd, full_text, page_offsets)

    return pd


def _section_span(full_text: str, start_header: str, end_header: Optional[str]):
    start_idx = full_text.find(start_header)
    if start_idx == -1:
        return None
    start_idx += len(start_header)
    if end_header:
        end_idx = full_text.find(end_header, start_idx)
        if end_idx == -1:
            end_idx = len(full_text)
    else:
        end_idx = len(full_text)
    return start_idx, end_idx


def _extract_eligibility_table(pd: PolicyDocument, full_text: str, page_offsets: List[int]):
    span = _section_span(full_text, "2. Eligibility Criteria", "3. Required Documents")
    if not span:
        return
    start, end = span
    block = full_text[start:end]
    # Drop the "Parameter" / "Policy Requirement" header line if present
    lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
    if lines[:2] == ["Parameter", "Policy Requirement"]:
        lines = lines[2:]

    # Pair up lines: label line, requirement line. Requirement lines are the
    # ones that (heuristically) start with a digit/INR/currency word/percent,
    # or contain typical requirement wording. Table cells always alternate
    # label -> requirement in these documents, so simple pairing works.
    i = 0
    while i < len(lines) - 1:
        label = lines[i]
        requirement = lines[i + 1]
        offset = start + block.find(label)
        page = _page_of_offset(page_offsets, offset)
        pd.eligibility_rows.append({
            "parameter": label,
            "requirement": requirement,
            "page": page,
        })
        i += 2


def _extract_bullet_section(pd: PolicyDocument, full_text: str, page_offsets: List[int],
                             start_header: str, end_header: Optional[str],
                             target_attr: str, key_field: str):
    span = _section_span(full_text, start_header, end_header)
    if not span:
        return
    start, end = span
    block = full_text[start:end]
    lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
    lines = [ln for ln in lines if not _is_boilerplate(ln)]
    items = []
    for raw_ln in lines:
        # Strip bullet glyphs / control chars some PDF extractors leave in place
        ln = re.sub(r"^[\W_]+", "", raw_ln).strip()
        if len(ln) < 2:
            continue
        offset = start + block.find(raw_ln)
        page = _page_of_offset(page_offsets, offset)
        items.append({key_field: ln, "page": page})
    setattr(pd, target_attr, items)


def _extract_rag_metadata(pd: PolicyDocument, full_text: str, page_offsets: List[int]):
    span = _section_span(full_text, "6. Suggested RAG Metadata", "6.1 Evaluation Guidance")
    if not span:
        return
    start, end = span
    block = full_text[start:end]
    lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
    if lines[:2] == ["Metadata Field", "Value"]:
        lines = lines[2:]
    i = 0
    while i < len(lines) - 1:
        key = lines[i].strip().lower()
        value = lines[i + 1].strip()
        pd.rag_metadata[key] = value
        i += 2
