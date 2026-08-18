"""
Deterministic normalization of extracted (parameter_label, requirement_text)
rows into typed structured requirements the rules engine can evaluate.

No LLM involved. Pure regex / keyword parsing. If a row cannot be confidently
parsed into a canonical numeric parameter, it is kept verbatim under
`loan_specific` so nothing is silently dropped or invented.
"""
from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

from pdf_parser import PolicyDocument

INR_NUM = re.compile(r"INR\s*([\d,]+)")
PLAIN_NUM = re.compile(r"([\d,]+)")
PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
RANGE_TO = re.compile(r"(\d+)\s*(?:to|-)\s*(\d+)")
MONTHS = re.compile(r"(\d+)\s*months?", re.I)
YEARS = re.compile(r"(\d+)\s*years?", re.I)


def _num(s: str) -> Optional[int]:
    m = PLAIN_NUM.search(s.replace(",", ""))
    return int(m.group(1)) if m else None


def _inr(s: str) -> Optional[int]:
    s2 = s.replace(",", "")
    m = INR_NUM.search(s.replace(",", " ").replace(" ", "")) or re.search(r"INR\s*(\d+)", s2)
    if m:
        return int(m.group(1))
    return None


def normalize_eligibility_row(label: str, requirement: str) -> Tuple[str, Dict]:
    """
    Returns (canonical_key, requirement_dict). canonical_key is one of a fixed
    set of parameter names, or a slugified version of the raw label when no
    canonical mapping applies (stored under loan_specific by the caller).
    """
    l = label.lower()
    req = requirement.strip()

    # --- Age ---
    if "age" in l:
        rng = RANGE_TO.search(req)
        if rng:
            return "eligible_age_range", {
                "min": int(rng.group(1)), "max": int(rng.group(2)), "unit": "years", "raw": req
            }
        n = _num(req)
        if "min" in l:
            return "min_age", {"value": n, "unit": "years", "raw": req}
        if "max" in l:
            return "max_age_at_maturity", {"value": n, "unit": "years", "raw": req}
        return "age_requirement", {"value": n, "unit": "years", "raw": req}

    # --- Income / turnover / profit ---
    if "income" in l or "turnover" in l or "net profit" in l or "profit" in l:
        n = _inr(req) or _num(req)
        period = "monthly" if "monthly" in l else ("annual" if "annual" in l else None)
        key = "min_income" if "income" in l else (
            "min_business_turnover" if "turnover" in l else "min_net_profit"
        )
        return key, {"value": n, "period": period, "unit": "INR", "raw": req, "label": label}

    # --- Credit score ---
    if "credit score" in l:
        n = _num(req)
        manual_review_below = None
        if "manual review" in req.lower():
            manual_review_below = n
        return "min_credit_score", {"value": n, "manual_review_below": manual_review_below, "raw": req, "label": label}

    # --- Employment duration ---
    if "employment" in l and "type" not in l:
        total_years = None
        current_years = None
        ym = YEARS.findall(req)
        if "current employer" in req.lower() and len(ym) >= 2:
            total_years, current_years = int(ym[0]), int(ym[1])
        elif ym:
            total_years = int(ym[0])
        return "min_employment_duration", {
            "total_years": total_years, "current_employer_years": current_years, "raw": req
        }

    # --- Loan amount (min/max, incl. domestic/overseas variants) ---
    if "loan amount" in l or "loan-to-value" in l or l.strip() == "loan-to-value":
        pct = PERCENT.search(req)
        if pct:
            return "max_ltv_percent", {"value": float(pct.group(1)), "raw": req}
        n = _inr(req)
        if "min" in l:
            return "min_loan_amount", {"value": n, "unit": "INR", "raw": req}
        if "domestic" in l:
            return "max_loan_amount_domestic", {"value": n, "unit": "INR", "raw": req}
        if "overseas" in l:
            return "max_loan_amount_overseas", {"value": n, "unit": "INR", "raw": req}
        return "max_loan_amount", {"value": n, "unit": "INR", "raw": req}

    # --- Tenure ---
    if "tenure" in l:
        n = None
        mm = MONTHS.search(req)
        if mm:
            n = int(mm.group(1))
        else:
            n2 = _num(req)
            n = n2 * 12 if n2 and "year" in req.lower() else n2
        return "max_tenure_months", {"value": n, "raw": req}

    # --- Vintage (business) ---
    if "vintage" in l:
        n = None
        ym = YEARS.search(req)
        if ym:
            n = int(ym.group(1))
        return "min_business_vintage_years", {"value": n, "raw": req}

    # --- Anything else: keep verbatim, slugified key, for loan_specific bucket ---
    slug = re.sub(r"[^a-z0-9]+", "_", l).strip("_")
    return slug, {"raw": req, "label": label}


CANONICAL_KEYS = {
    "min_age", "max_age_at_maturity", "eligible_age_range", "age_requirement",
    "min_income", "min_business_turnover", "min_net_profit", "min_credit_score",
    "min_employment_duration", "min_loan_amount", "max_loan_amount",
    "max_loan_amount_domestic", "max_loan_amount_overseas", "max_ltv_percent",
    "max_tenure_months", "min_business_vintage_years",
}


def build_structured_requirements(pd: PolicyDocument, source_page_offset: int = 0) -> Dict:
    """
    Produces the normalized requirement catalog for a single policy document.
    """
    params: Dict[str, Dict] = {}
    loan_specific: Dict[str, Dict] = {}

    for row in pd.eligibility_rows:
        key, data = normalize_eligibility_row(row["parameter"], row["requirement"])
        data["source"] = {"document": pd.file_name, "page": row["page"]}
        if key in CANONICAL_KEYS:
            params[key] = data
        else:
            loan_specific[key] = data

    documents = [
        {"document": d["document"], "source": {"document": pd.file_name, "page": d["page"]}}
        for d in pd.required_documents
    ]

    # Mandatory-failure hints called out explicitly in Special Conditions text
    mandatory_hints = [
        c["text"] for c in pd.special_conditions
        if "mandatory" in c["text"].lower() and "missing" in c["text"].lower()
    ]

    return {
        "bank": pd.rag_metadata.get("bank", "").replace(" (synthetic)", "").strip() or None,
        "loan_type": pd.rag_metadata.get("loan_type"),
        "policy_code": pd.rag_metadata.get("policy_code"),
        "policy_year": pd.rag_metadata.get("policy_year"),
        "source_document": pd.file_name,
        "parameters": params,
        "loan_specific": loan_specific,
        "required_documents": documents,
        "mandatory_failure_hints": mandatory_hints,
    }
