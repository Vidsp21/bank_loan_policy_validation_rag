"""Schema-flexible application normalizer for policy eligibility evaluation."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from json_io import deep_get, find_first_value
from utils import compute_employment_years


def _unwrap_value(value: Any) -> Any:
    if isinstance(value, dict):
        for key in ("value", "Value", "VALUE"):
            if key in value:
                return value[key]
    return value


def _as_number(value: Any, integer: bool = False) -> Optional[float | int]:
    value = _unwrap_value(value)
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value) if integer else float(value)
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text or text.lower() in {"na", "n/a", "null", "none", "-"}:
            return None
        try:
            num = float(text)
            return int(num) if integer else num
        except ValueError:
            return None
    return None


def _as_text(value: Any) -> Optional[str]:
    value = _unwrap_value(value)
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    return str(value)


def _normalize_bank_name(value: Any) -> Optional[str]:
    txt = _as_text(value)
    return txt.upper() if txt else None


def _normalize_loan_type(value: Any) -> Optional[str]:
    txt = _as_text(value)
    if not txt:
        return None
    return txt.strip().upper().replace("-", "_").replace(" ", "_")


def _normalize_date(value: Any) -> Optional[str]:
    txt = _as_text(value)
    if not txt:
        return None
    formats = [
        "%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%Y/%m/%d", "%d %b %Y", "%d %B %Y",
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(txt, fmt)
            return dt.strftime("%d/%m/%Y")
        except ValueError:
            continue
    return txt


def _normalize_documents(raw_docs: Any) -> tuple[List[str], Dict[str, Dict[str, Any]]]:
    """
    Returns (canonical document codes, per-code metadata).
    Metadata is only populated when the source item is an object carrying
    explicit quantity/period facts (e.g. Document AI output); a plain list
    of code strings (the current C2/legacy shape) yields an empty metadata
    dict, which downstream evaluation treats as UNAVAILABLE rather than 0
    or an assumed pass, per policy #5/#13.
    """
    if raw_docs is None:
        return [], {}
    docs: List[str] = []
    meta: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_docs, list):
        raw_list = raw_docs
    else:
        raw_list = [raw_docs]

    synonym_map = {
        "AADHAR": "AADHAAR",
        "AADHAAR": "AADHAAR",
        "PAN CARD": "PAN",
        "PAN": "PAN",
        "PAY SLIP": "PAYSLIP",
        "PAYSLIP": "PAYSLIP",
        "FORM 16": "FORM16",
        "FORM16": "FORM16",
        "BANK STATEMENT": "BANK_STATEMENT",
        "ACCOUNT STATEMENT": "BANK_STATEMENT",
    }

    seen = set()
    for item in raw_list:
        item_meta: Dict[str, Any] = {}
        if isinstance(item, dict):
            label = _as_text(
                item.get("document_type")
                or item.get("documentType")
                or item.get("type")
                or item.get("document")
            )
            count = _as_number(
                item.get("count") or item.get("quantity") or item.get("number")
                or item.get("num_copies") or item.get("copies"),
                integer=True,
            )
            period_months = _as_number(
                item.get("period_months") or item.get("periodMonths") or item.get("months"),
                integer=True,
            )
            if count is not None:
                item_meta["count"] = count
            if period_months is not None:
                item_meta["period_months"] = period_months
        else:
            label = _as_text(item)
        if not label:
            continue
        canon_key = label.upper().replace("_", " ").strip()
        canon = synonym_map.get(canon_key, canon_key.replace(" ", "_"))
        if canon not in seen:
            seen.add(canon)
            docs.append(canon)
        if item_meta:
            meta.setdefault(canon, {}).update(item_meta)
    return docs, meta


def _pick(raw: Dict[str, Any], paths: List[List[str]], aliases: List[str]) -> Any:
    for path in paths:
        value = deep_get(raw, path)
        if value is not None:
            return value
    return find_first_value(raw, aliases)


def normalize_application(raw: Dict[str, Any], requested_application_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Precedence order per field:
      1) compact schema paths (loan_application/candidate/...)
      2) nested RAG-1 style paths (digitalProfile/application/...)
      3) recursive alias lookup across document
    Missing values remain None.
    """
    application_id = _as_text(_pick(raw, [
        ["application_id"],
        ["applicationId"],
        ["digitalProfile", "application_data", "application_id"],
        ["digitalProfile", "application_data", "applicationId"],
    ], ["application_id", "applicationId", "app_id", "id"])) or requested_application_id

    bank_name = _normalize_bank_name(_pick(raw, [
        ["loan_application", "bank_name"],
        ["loanApplication", "bankName"],
        ["application", "loan_application", "bank_name"],
        ["loanDetails", "bankName"],
        ["loan_details", "bank_name"],
        ["application", "user_declared_data", "loan_provider"],
    ], []))

    loan_type = _normalize_loan_type(_pick(raw, [
        ["loan_application", "loan_type"],
        ["loanApplication", "loanType"],
        ["digitalProfile", "application_data", "loan_type"],
        ["application", "user_declared_data", "loan_type"],
    ], ["loan_type", "loanType"]))

    loan_amount = _as_number(_pick(raw, [
        ["loan_application", "loan_amount"],
        ["loanApplication", "loanAmount"],
        ["digitalProfile", "application_data", "loan_amount"],
    ], ["loan_amount", "loanAmount"]), integer=True)

    loan_tenure_months = _as_number(_pick(raw, [
        ["loan_application", "loan_tenure_months"],
        ["loanApplication", "loanTenureMonths"],
        ["digitalProfile", "application_data", "loan_tenure_months"],
    ], ["loan_tenure_months", "loanTenureMonths", "tenure_months"]), integer=True)

    date_of_birth = _normalize_date(_pick(raw, [
        ["candidate", "date_of_birth"],
        ["candidate", "dateOfBirth"],
        ["digitalProfile", "application_data", "date_of_birth"],
        ["digitalProfile", "evidence_reconciliation", "reconciled_data", "identity", "date_of_birth", "value"],
    ], ["date_of_birth", "dateOfBirth", "dob"]))

    age = _as_number(_pick(raw, [
        ["candidate", "age"],
    ], ["age"]), integer=True)
    if age is None and date_of_birth:
        try:
            dob_dt = datetime.strptime(date_of_birth, "%d/%m/%Y")
            now = datetime.utcnow()
            age = now.year - dob_dt.year - ((now.month, now.day) < (dob_dt.month, dob_dt.day))
        except ValueError:
            age = None

    joining_date = _normalize_date(_pick(raw, [
        ["candidate", "joining_date"],
        ["candidate", "joiningDate"],
        ["digitalProfile", "application_data", "joining_date"],
    ], ["joining_date", "joiningDate", "employment_start_date"]))

    candidate = {
        "age": age,
        "date_of_birth": date_of_birth,
        "monthly_income": _as_number(_pick(raw, [
            ["candidate", "monthly_income"],
            ["candidate", "monthlyIncome"],
            ["digitalProfile", "application_data", "monthly_income"],
        ], ["monthly_income", "monthlyIncome"]), integer=True),
        "annual_income": _as_number(_pick(raw, [
            ["candidate", "annual_income"],
            ["candidate", "annualIncome"],
        ], ["annual_income", "annualIncome"]), integer=True),
        "employer": _as_text(_pick(raw, [["candidate", "employer"], ["digitalProfile", "application_data", "employer"]], ["employer"])),
        "occupation": _as_text(_pick(raw, [["candidate", "occupation"], ["digitalProfile", "application_data", "occupation"]], ["occupation"])),
        "designation": _as_text(_pick(raw, [["candidate", "designation"], ["digitalProfile", "application_data", "designation"]], ["designation"])),
        "employment_type": _as_text(_pick(raw, [["candidate", "employment_type"], ["candidate", "employmentType"]], ["employment_type", "employmentType"])),
        "joining_date": joining_date,
        "credit_score": _as_number(_pick(raw, [["candidate", "credit_score"], ["candidate", "creditScore"]], ["credit_score", "creditScore"]), integer=True),
        "cibil_score": _as_number(_pick(raw, [["candidate", "cibil_score"], ["candidate", "cibilScore"]], ["cibil_score", "cibilScore"]), integer=True),
        "existing_loans": _as_number(_pick(raw, [["candidate", "existing_loans"], ["candidate", "existingLoans"]], ["existing_loans", "existingLoans"]), integer=True),
        "emi_obligations": _as_number(_pick(raw, [["candidate", "emi_obligations"], ["candidate", "emiObligations"]], ["emi_obligations", "emiObligations"]), integer=True),
        "existing_emi_burden": _as_number(_pick(raw, [["candidate", "existing_emi_burden"], ["candidate", "existingEmiBurden"]], ["existing_emi_burden", "existingEmiBurden"])),
        "debt_to_income_ratio": _as_number(_pick(raw, [["candidate", "debt_to_income_ratio"], ["candidate", "debtToIncomeRatio"]], ["debt_to_income_ratio", "debtToIncomeRatio"])),
        "number_of_dependents": _as_number(_pick(raw, [["candidate", "number_of_dependents"], ["candidate", "numberOfDependents"]], ["number_of_dependents", "numberOfDependents"]), integer=True),
        "credit_history": _as_text(_pick(raw, [["candidate", "credit_history"], ["candidate", "creditHistory"]], ["credit_history", "creditHistory"])),
    }

    employment_years = compute_employment_years(candidate.get("joining_date"))
    if employment_years is not None:
        candidate["employment_duration_years"] = employment_years

    documents, document_meta = _normalize_documents(_pick(raw, [
        ["documents"],
        ["application", "documents"],
        ["digitalProfile", "documents"],
    ], ["documents", "uploaded_documents", "document_list"]))

    verification_result = _pick(raw, [
        ["verification_result"],
        ["verificationResult"],
        ["verification"],
        ["digitalProfile", "validation"],
    ], ["verification_result", "verificationResult", "verification"]) or {}

    return {
        "application_id": application_id,
        "bank_name": bank_name,
        "loan_type": loan_type,
        "loan_amount": loan_amount,
        "loan_tenure_months": loan_tenure_months,
        "candidate": candidate,
        "documents": documents,
        "document_meta": document_meta,
        "verification_result": verification_result,
    }
