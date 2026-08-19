"""
Deterministic Python comparison logic. No LLM, no embedding similarity is
used to produce MATCH / FAIL / UNAVAILABLE / NOT_APPLICABLE statuses or the
score. RAG is only used upstream to retrieve the requirement clauses; this
module purely evaluates candidate facts against already-structured
requirements.
"""
from __future__ import annotations

import re
from typing import Dict, Any, List, Optional

STATUS_MATCH = "MATCH"
STATUS_FAIL = "FAIL"
STATUS_UNAVAILABLE = "UNAVAILABLE"
STATUS_NOT_APPLICABLE = "NOT_APPLICABLE"

TRACKED_CANDIDATE_FIELDS = {
    "credit_score",
    "cibil_score",
    "existing_loans",
    "emi_obligations",
    "debt_to_income_ratio",
    "number_of_dependents",
    "credit_history",
}

# Default importance weights used in the final weighted score. Higher-weight
# parameters contribute more to the overall compliance evaluation.
PARAMETER_WEIGHTS = {
    "min_age": 10,
    "eligible_age_range": 10,
    "max_age_at_maturity": 8,
    "min_income": 18,
    "min_credit_score": 15,
    "min_employment_duration": 12,
    "min_loan_amount": 8,
    "max_loan_amount": 12,
    "max_loan_amount_domestic": 10,
    "max_loan_amount_overseas": 10,
    "max_tenure_months": 8,
    "min_business_turnover": 12,
    "min_net_profit": 12,
    "min_business_vintage_years": 10,
    "max_ltv_percent": 10,
}


def _get_parameter_weight(key: str) -> float:
    return float(PARAMETER_WEIGHTS.get(key, 5.0))


def _param_result(required: Any, candidate: Any, status: str, note: Optional[str] = None,
                 weight: Optional[float] = None) -> Dict:
    d = {"required": required, "candidate": candidate, "status": status}
    if weight is not None:
        d["weight"] = float(weight)
        d["weighted_score"] = float(weight if status == STATUS_MATCH else 0.0)
    if note:
        d["note"] = note
    return d


def evaluate_age(req: Dict, candidate: Dict) -> Optional[Dict]:
    age = candidate.get("age")
    if age is None:
        return _param_result(req.get("value") or {"min": req.get("min"), "max": req.get("max")},
                              None, STATUS_UNAVAILABLE, "candidate age missing")
    if "min" in req and "max" in req:
        ok = req["min"] <= age <= req["max"]
        return _param_result(f"{req['min']}-{req['max']} years", age,
                              STATUS_MATCH if ok else STATUS_FAIL)
    ok = age >= req["value"]
    return _param_result(f">= {req['value']} years", age, STATUS_MATCH if ok else STATUS_FAIL)


def evaluate_max_age(req: Dict, candidate: Dict) -> Optional[Dict]:
    age = candidate.get("age")
    if age is None:
        return _param_result(f"<= {req.get('value')} years", None, STATUS_UNAVAILABLE,
                              "candidate age missing")
    ok = age <= req["value"]
    return _param_result(f"<= {req['value']} years", age, STATUS_MATCH if ok else STATUS_FAIL)


def evaluate_income(req: Dict, candidate: Dict) -> Optional[Dict]:
    period = req.get("period")
    if period == "monthly":
        candidate_val = candidate.get("monthly_income")
    elif period == "annual":
        candidate_val = candidate.get("annual_income")
    else:
        candidate_val = candidate.get("monthly_income") or candidate.get("annual_income")
    required_val = req.get("value")
    if required_val is None:
        return None
    if candidate_val is None:
        return _param_result(f">= INR {required_val} ({period or 'unspecified'})", None,
                              STATUS_UNAVAILABLE, "candidate income missing")
    ok = candidate_val >= required_val
    return _param_result(f">= INR {required_val} ({period or 'unspecified'})", candidate_val,
                          STATUS_MATCH if ok else STATUS_FAIL)


def evaluate_credit_score(req: Dict, candidate: Dict) -> Optional[Dict]:
    score = candidate.get("credit_score")
    if score is None:
        score = candidate.get("cibil_score")
    required_val = req.get("value")
    if required_val is None:
        return None
    if score is None:
        return _param_result(f">= {required_val}", None, STATUS_UNAVAILABLE,
                              "candidate credit score missing -> recommend MANUAL_REVIEW")
    ok = score >= required_val
    note = None
    if not ok and req.get("manual_review_below") is not None and score < req["manual_review_below"]:
        note = "policy indicates MANUAL_REVIEW rather than automatic FAIL for below-threshold scores"
    return _param_result(f">= {required_val}", score, STATUS_MATCH if ok else STATUS_FAIL, note)


def evaluate_employment_duration(req: Dict, candidate: Dict) -> Optional[Dict]:
    total_years = req.get("total_years")
    if total_years is None:
        return None
    joining_date = candidate.get("joining_date")
    candidate_years = candidate.get("employment_duration_years")  # optional pre-computed field
    if candidate_years is None:
        return _param_result(f">= {total_years} years", None, STATUS_UNAVAILABLE,
                              "candidate employment duration not available (need joining_date/tenure)")
    ok = candidate_years >= total_years
    return _param_result(f">= {total_years} years", candidate_years, STATUS_MATCH if ok else STATUS_FAIL)


def evaluate_loan_amount_max(req: Dict, candidate_loan: Dict, key_hint: str = "") -> Optional[Dict]:
    required_val = req.get("value")
    if required_val is None:
        return None
    requested = candidate_loan.get("loan_amount")
    if requested is None:
        return _param_result(f"<= INR {required_val}", None, STATUS_UNAVAILABLE,
                              "requested loan amount missing")
    ok = requested <= required_val
    return _param_result(f"<= INR {required_val}", requested, STATUS_MATCH if ok else STATUS_FAIL)


def evaluate_loan_amount_min(req: Dict, candidate_loan: Dict) -> Optional[Dict]:
    required_val = req.get("value")
    if required_val is None:
        return None
    requested = candidate_loan.get("loan_amount")
    if requested is None:
        return _param_result(f">= INR {required_val}", None, STATUS_UNAVAILABLE,
                              "requested loan amount missing")
    ok = requested >= required_val
    return _param_result(f">= INR {required_val}", requested, STATUS_MATCH if ok else STATUS_FAIL)


def evaluate_tenure(req: Dict, candidate_loan: Dict) -> Optional[Dict]:
    required_val = req.get("value")
    if required_val is None:
        return None
    tenure = candidate_loan.get("loan_tenure_months")
    if tenure is None:
        return _param_result(f"<= {required_val} months", None, STATUS_UNAVAILABLE,
                              "requested tenure missing")
    ok = tenure <= required_val
    return _param_result(f"<= {required_val} months", tenure, STATUS_MATCH if ok else STATUS_FAIL)


# Registry: canonical requirement key -> evaluator function + which candidate
# sub-object it needs ("candidate" or "loan_application").
_EVALUATORS = {
    "min_age": ("candidate", evaluate_age),
    "eligible_age_range": ("candidate", evaluate_age),
    "max_age_at_maturity": ("candidate", evaluate_max_age),
    "min_income": ("candidate", evaluate_income),
    "min_credit_score": ("candidate", evaluate_credit_score),
    "min_employment_duration": ("candidate", evaluate_employment_duration),
    "max_loan_amount": ("loan_application", evaluate_loan_amount_max),
    "max_loan_amount_domestic": ("loan_application", evaluate_loan_amount_max),
    "max_loan_amount_overseas": ("loan_application", evaluate_loan_amount_max),
    "min_loan_amount": ("loan_application", evaluate_loan_amount_min),
    "max_tenure_months": ("loan_application", evaluate_tenure),
    # min_business_turnover, min_net_profit, min_business_vintage_years,
    # max_ltv_percent intentionally omitted: the compact MongoDB eligibility
    # profile in this pipeline does not carry those candidate facts, so they
    # are reported UNAVAILABLE rather than guessed (see below).
}

# Requirement keys that are recognized (have a real-world meaning) but for
# which the current candidate schema has no corresponding field at all.
_NO_CANDIDATE_FIELD_KEYS = {
    "min_business_turnover", "min_net_profit", "min_business_vintage_years",
    "max_ltv_percent",
}


# Maps the compact OCR document codes coming from MongoDB to the phrases
# that show up in policy "Required Documents" clauses, so e.g. PAYSLIP
# matches "Latest 3 salary slips". Extend as new document types appear.
DOCUMENT_SYNONYMS = {
    "AADHAAR": ["aadhaar"],
    "PAN": ["pan"],
    "PAYSLIP": ["salary slip", "payslip"],
    "FORM16": ["form 16", "form16", "income-tax return", "income tax return"],
    "BANK_STATEMENT": ["bank statement"],
    "PROPERTY_DOCUMENTS": ["property title", "property document"],
    "GST_RETURNS": ["gst"],
    "BUSINESS_REGISTRATION": ["business registration"],
    "ADMISSION_LETTER": ["admission", "offer letter"],
    "MARKSHEET": ["mark sheet", "academic"],
    "GOLD_DECLARATION": ["gold ownership", "pledge"],
}


_QUANTITY_RE = re.compile(
    r"(\d+)\s+(?:salary\s+slips?|pay\s*slips?|slips?|copies|sets|statements?)", re.I
)
_PERIOD_MONTHS_RE = re.compile(r"(\d+)\s*-?\s*months?\b", re.I)


def _parse_document_requirement(label: str) -> "tuple[Optional[int], Optional[int]]":
    """
    Best-effort extraction of a document quantity (e.g. '3 salary slips')
    and/or a period-in-months (e.g. '6 months bank statement') from a
    policy's free-text required-document clause. Returns (None, None) when
    the clause names a document type without a quantity/period constraint;
    callers must not guess a default in that case.
    """
    quantity = None
    period_months = None
    q_match = _QUANTITY_RE.search(label)
    if q_match:
        quantity = int(q_match.group(1))
    p_match = _PERIOD_MONTHS_RE.search(label)
    if p_match:
        period_months = int(p_match.group(1))
    return quantity, period_months


def evaluate_documents(required_documents: List[Dict], candidate_documents: List[str],
                        document_meta: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict:
    """
    For each policy-required document: checks type presence, and, when the
    policy clause specifies a quantity or period (e.g. "3 salary slips",
    "6 months bank statement"), checks that too against document_meta.
    document_meta maps a canonical document code (e.g. "PAYSLIP") to
    {"count": int, "period_months": int} when the application data supplied
    it. If the policy requires a quantity/period but the application data
    doesn't carry it, that requirement is UNAVAILABLE (never assumed MATCH).
    """
    document_meta = document_meta or {}
    have_codes = [d.upper() for d in (candidate_documents or [])]
    missing = []
    matched = []
    unavailable = []
    for rd in required_documents:
        label = rd["document"]
        label_lower = label.lower()
        found_code = None
        for code in have_codes:
            phrases = DOCUMENT_SYNONYMS.get(code, [code.lower().replace("_", " ")])
            if any(p in label_lower for p in phrases):
                found_code = code
                break

        if found_code is None:
            missing.append({"document": label, "source": rd["source"], "reason": "document type not provided"})
            continue

        required_qty, required_period = _parse_document_requirement(label)
        meta = document_meta.get(found_code, {})
        reasons = []
        status = STATUS_MATCH

        if required_qty is not None:
            provided_qty = meta.get("count")
            if provided_qty is None:
                status = STATUS_UNAVAILABLE
                reasons.append(f"requires {required_qty}; quantity not provided in application data")
            elif provided_qty < required_qty:
                status = STATUS_FAIL
                reasons.append(f"requires {required_qty}, provided {provided_qty}")

        if required_period is not None and status != STATUS_FAIL:
            provided_period = meta.get("period_months")
            if provided_period is None:
                status = STATUS_UNAVAILABLE
                reasons.append(f"requires {required_period}-month period; period not provided in application data")
            elif provided_period < required_period:
                status = STATUS_FAIL
                reasons.append(f"requires {required_period}-month period, provided {provided_period}")

        entry = {"document": label, "source": rd["source"]}
        if reasons:
            entry["reason"] = "; ".join(reasons)

        if status == STATUS_MATCH:
            matched.append(entry)
        elif status == STATUS_FAIL:
            missing.append(entry)
        else:
            unavailable.append(entry)

    return {"matched": matched, "missing": missing, "unavailable": unavailable}


def evaluate_application(structured_requirements: Dict, candidate: Dict,
                          loan_application: Dict, documents: List[str],
                          document_meta: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict:
    """
    Returns the parameter-by-parameter evaluation, a weighted score, and
    eligibility status per the scoring rules:
      weighted_score = matched_weight / total_applicable_weight * 100
      Mandatory failures (missing required docs, or explicit mandatory-clause
      failures) override a high percentage score -> NOT_ELIGIBLE.
    """
    params = structured_requirements.get("parameters", {})
    results: Dict[str, Dict] = {}

    for key, req in params.items():
        weight = _get_parameter_weight(key)
        entry = _EVALUATORS.get(key)
        if entry is None:
            if key in _NO_CANDIDATE_FIELD_KEYS:
                results[key] = _param_result(req.get("value") or req.get("raw"), None,
                                              STATUS_UNAVAILABLE,
                                              "no corresponding field in candidate eligibility profile",
                                              weight)
            else:
                results[key] = _param_result(req.get("raw"), None, STATUS_NOT_APPLICABLE,
                                              "no automated evaluator for this parameter",
                                              weight)
            continue
        scope, fn = entry
        source_obj = candidate if scope == "candidate" else loan_application
        outcome = fn(req, source_obj)
        if outcome is None:
            results[key] = _param_result(req.get("raw"), None, STATUS_NOT_APPLICABLE,
                                          "requirement value could not be parsed from policy text",
                                          weight)
        else:
            outcome["source"] = req.get("source")
            outcome["weight"] = weight
            outcome["weighted_score"] = float(weight if outcome["status"] == STATUS_MATCH else 0.0)
            results[key] = outcome

    # Documents (type presence, plus quantity/period when the policy clause specifies one)
    doc_eval = evaluate_documents(structured_requirements.get("required_documents", []), documents, document_meta)
    missing_documents = [m["document"] for m in doc_eval["missing"]]
    document_manual_review_flags = [
        {"parameter": "required_documents", "reason": f"{u['document']}: {u.get('reason', 'quantity/period not verifiable')}"}
        for u in doc_eval.get("unavailable", [])
    ]

    # Score: weighted sum across applicable parameters (MATCH or FAIL only)
    applicable = {k: v for k, v in results.items() if v["status"] in (STATUS_MATCH, STATUS_FAIL)}
    matched = sum(1 for v in applicable.values() if v["status"] == STATUS_MATCH)
    failed = sum(1 for v in applicable.values() if v["status"] == STATUS_FAIL)
    unavailable = sum(1 for v in results.values() if v["status"] == STATUS_UNAVAILABLE)
    total_applicable_weight = sum(v.get("weight", 0.0) for v in applicable.values())
    matched_weight = sum(v.get("weight", 0.0) for v in applicable.values() if v["status"] == STATUS_MATCH)
    score = round((matched_weight / total_applicable_weight) * 100, 2) if total_applicable_weight else 0.0

    failed_requirements = [
        {"parameter": k, **v} for k, v in results.items() if v["status"] == STATUS_FAIL
    ]

    # Mandatory override: missing required documents => NOT_ELIGIBLE regardless of score.
    mandatory_override = len(missing_documents) > 0
    manual_review_flags = [
        {"parameter": k, "reason": v["note"]}
        for k, v in results.items() if v.get("note") and "MANUAL_REVIEW" in v["note"]
    ] + document_manual_review_flags

    tracked_candidate_fields = {}
    for field in sorted(TRACKED_CANDIDATE_FIELDS):
        if field in candidate:
            tracked_candidate_fields[field] = candidate[field]

    if mandatory_override:
        policy_status = "NOT_ELIGIBLE"
    elif failed_requirements:
        policy_status = "NOT_ELIGIBLE"
    elif unavailable > 0 or manual_review_flags:
        policy_status = "MANUAL_REVIEW"
    else:
        policy_status = "ELIGIBLE"

    return {
        "policy_compliance_score": score,
        "parameters_checked": len(results),
        "parameters_matched": matched,
        "parameters_failed": failed,
        "parameters_unavailable": unavailable,
        "parameters": results,
        "failed_requirements": failed_requirements,
        "missing_documents": missing_documents,
        "policy_status": policy_status,
        "manual_review_flags": manual_review_flags,
        "tracked_candidate_fields": tracked_candidate_fields,
    }
