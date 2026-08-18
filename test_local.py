"""
Local test script for the Policy Compliance RAG module. No live MongoDB is
required (uses mongomock, an in-memory MongoDB stand-in). ChromaDB evidence
retrieval requires the embedding model, which requires network access on
first run (see README) — if unavailable, the script still validates the
core deterministic evaluation using the structured requirements catalog.

Usage:
    python ingest.py        # builds requirements_catalog.json + chroma_store
    python test_local.py    # runs one generic dynamic evaluation end to end
"""
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import mongomock

from input_normalizer import normalize_application
from json_io import deep_get
from json_io import load_json_file
from mongo_repository import MongoRepository
from policy_retriever import PolicyRetriever
from utils import compute_employment_years

SAMPLE_PATH = os.path.join(os.path.dirname(__file__), "sample_mongo_document_clean.json")
DEFAULT_PARAMETER_WEIGHT = float(os.getenv("DEFAULT_POLICY_PARAMETER_WEIGHT", "10"))


def build_canonical_application(raw_application: dict) -> dict:
    normalized = normalize_application(raw_application)

    application_id = normalized.get("application_id")
    if not application_id:
        raise ValueError("Input JSON does not contain application_id in supported locations")

    bank_name = normalized.get("bank_name")
    if not bank_name:
        # Local-test fallback only: use reconciled banking name when the sample
        # payload does not carry an explicit loan provider field.
        bank_name = deep_get(
            raw_application,
            [
                "digitalProfile",
                "evidence_reconciliation",
                "reconciled_data",
                "banking",
                "bank_name",
                "value",
            ],
        )
    if not bank_name:
        raise ValueError("Unable to determine bank_name for local test sample")

    loan_type = normalized.get("loan_type")
    if not loan_type:
        raise ValueError("Unable to determine loan_type for local test sample")

    return {
        "application_id": application_id,
        "loan_application": {
            "bank_name": bank_name,
            "loan_type": loan_type,
            "loan_amount": normalized.get("loan_amount"),
            "loan_tenure_months": normalized.get("loan_tenure_months"),
        },
        "candidate": normalized.get("candidate") or {},
        "documents": normalized.get("documents") or [],
        "verification_result": normalized.get("verification_result") or {},
    }


def make_repo_with_sample(application: dict) -> MongoRepository:
    client = mongomock.MongoClient()
    repo = MongoRepository(database="loan_processing", collection="applications", client=client)
    client["loan_processing"]["applications"].insert_one(dict(application))
    return repo


def _normalize_name(name: str) -> str:
    return "".join(ch for ch in (name or "").lower() if ch.isalnum())


def _to_number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _flatten_candidate_context(loan_application: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for k, v in (loan_application or {}).items():
        flat[_normalize_name(k)] = v
    for k, v in (candidate or {}).items():
        flat[_normalize_name(k)] = v
    return flat


def _is_applicable(requirement: Dict[str, Any], loan_type: str) -> bool:
    applies_to = requirement.get("applies_to") or requirement.get("loan_type")
    if not applies_to:
        return True
    return _normalize_name(str(applies_to)) == _normalize_name(loan_type)


def _choose_candidate_value(param_name: str, requirement: Dict[str, Any], context: Dict[str, Any]) -> Any:
    key = _normalize_name(param_name)

    # direct exact/contains matching
    if key in context:
        return context[key]
    for ck, cv in context.items():
        if key in ck or ck in key:
            return cv

    # generic requirement-hint based matching
    if "income" in key:
        period = str(requirement.get("period") or "").lower()
        if period == "annual" and "annualincome" in context:
            return context.get("annualincome")
        if period == "monthly" and "monthlyincome" in context:
            return context.get("monthlyincome")
        return context.get("monthlyincome", context.get("annualincome"))

    if "age" in key:
        return context.get("age")
    if "credit" in key:
        return context.get("creditscore", context.get("cibilscore"))
    if "tenure" in key:
        return context.get("loantenuremonths")
    if "loanamount" in key or ("loan" in key and "amount" in key):
        return context.get("loanamount")
    if "employment" in key and "duration" in key:
        return context.get("employmentdurationyears")

    return None


def _status_numeric(param_name: str, requirement: Dict[str, Any], candidate_value: Any) -> Tuple[str, Any]:
    cnum = _to_number(candidate_value)
    if cnum is None:
        return "UNAVAILABLE", candidate_value

    pkey = _normalize_name(param_name)
    min_v = _to_number(requirement.get("min"))
    max_v = _to_number(requirement.get("max"))
    value_v = _to_number(requirement.get("value"))
    if value_v is None:
        # Generic support for alternate numeric requirement fields.
        for alt in ("total_years", "current_employer_years", "years", "months", "percent"):
            value_v = _to_number(requirement.get(alt))
            if value_v is not None:
                break

    if min_v is not None and max_v is not None:
        return ("MATCH" if min_v <= cnum <= max_v else "FAIL"), cnum

    if min_v is not None:
        return ("MATCH" if cnum >= min_v else "FAIL"), cnum

    if max_v is not None:
        return ("MATCH" if cnum <= max_v else "FAIL"), cnum

    if value_v is not None:
        if pkey.startswith("min") or "minimum" in pkey:
            return ("MATCH" if cnum >= value_v else "FAIL"), cnum
        if pkey.startswith("max") or "maximum" in pkey:
            return ("MATCH" if cnum <= value_v else "FAIL"), cnum
        if "range" in pkey:
            return "NOT_APPLICABLE", cnum
        return ("MATCH" if cnum == value_v else "FAIL"), cnum

    return "NOT_APPLICABLE", candidate_value


def _status_text_or_bool(requirement: Dict[str, Any], candidate_value: Any) -> str:
    if candidate_value is None:
        return "UNAVAILABLE"

    expected = requirement.get("equals")
    if expected is None:
        expected = requirement.get("value") if isinstance(requirement.get("value"), (str, bool)) else None
    if expected is None:
        return "NOT_APPLICABLE"

    if isinstance(expected, bool):
        return "MATCH" if bool(candidate_value) is expected else "FAIL"

    return "MATCH" if _normalize_name(str(candidate_value)) == _normalize_name(str(expected)) else "FAIL"


def _resolve_weight(requirement: Dict[str, Any], parameter_name: str,
                    weight_map: Optional[Dict[str, Any]] = None) -> float:
    if isinstance(requirement, dict):
        req_weight = _to_number(requirement.get("weight"))
        if req_weight is not None and req_weight > 0:
            return float(req_weight)

    if isinstance(weight_map, dict):
        w = _to_number(weight_map.get(parameter_name))
        if w is None:
            w = _to_number(weight_map.get(_normalize_name(parameter_name)))
        if w is not None and w > 0:
            return float(w)

    return float(DEFAULT_PARAMETER_WEIGHT)


def _evaluate_dynamic_parameters(structured: Dict[str, Any], loan_application: Dict[str, Any],
                                 candidate: Dict[str, Any], documents: List[str]) -> Dict[str, Any]:
    context = _flatten_candidate_context(loan_application, candidate)
    parameters: Dict[str, Dict[str, Any]] = {}
    failed_requirements: List[Dict[str, Any]] = []
    unavailable_requirements: List[Dict[str, Any]] = []
    configured_weights = structured.get("parameter_weights") if isinstance(structured, dict) else None

    raw_documents = [str(d).upper() for d in (documents or [])]
    required_documents = structured.get("required_documents", [])
    missing_documents: List[str] = []
    if required_documents:
        for doc_rule in required_documents:
            label = str(doc_rule.get("document") or "").strip()
            if not label:
                continue
            token = _normalize_name(label)
            found = any(
                token
                and (
                    token in _normalize_name(doc)
                    or _normalize_name(doc) in token
                    or any(part and part in _normalize_name(doc) for part in token.split("card"))
                )
                for doc in raw_documents
            )
            if not found:
                missing_documents.append(label)

        parameters["required_documents"] = {
            "policy_requirement": [d.get("document") for d in required_documents if d.get("document")],
            "candidate_value": documents,
            "status": "MATCH" if not missing_documents else "FAIL",
            "weight": _resolve_weight({"weight": None}, "required_documents", configured_weights),
            "score": 0.0,
            "source": required_documents[0].get("source") if required_documents else None,
        }
        if parameters["required_documents"]["status"] == "MATCH":
            parameters["required_documents"]["score"] = float(parameters["required_documents"]["weight"])

    dynamic_rules: Dict[str, Dict[str, Any]] = {}
    dynamic_rules.update(structured.get("parameters", {}) or {})
    dynamic_rules.update(structured.get("loan_specific", {}) or {})

    applicable_count = 0
    matched_count = 0
    total_score = 0.0
    applicable_weight_sum = 0.0

    for param_name, requirement in dynamic_rules.items():
        if not isinstance(requirement, dict):
            continue

        if not _is_applicable(requirement, str(loan_application.get("loan_type") or "")):
            weight = _resolve_weight(requirement, param_name, configured_weights)
            parameters[param_name] = {
                "policy_requirement": requirement,
                "candidate_value": None,
                "status": "NOT_APPLICABLE",
                "weight": weight,
                "score": 0.0,
                "source": requirement.get("source"),
            }
            continue

        candidate_value = _choose_candidate_value(param_name, requirement, context)

        numeric_markers = {
            "min", "max", "value", "total_years", "current_employer_years", "years", "months", "percent"
        }
        if any(k in requirement for k in numeric_markers) and not isinstance(requirement.get("value"), (str, bool)):
            status, normalized_candidate = _status_numeric(param_name, requirement, candidate_value)
            candidate_out = normalized_candidate
        else:
            status = _status_text_or_bool(requirement, candidate_value)
            candidate_out = candidate_value

        weight = _resolve_weight(requirement, param_name, configured_weights)
        score = float(weight) if status == "MATCH" else 0.0

        parameters[param_name] = {
            "policy_requirement": requirement,
            "candidate_value": candidate_out,
            "status": status,
            "weight": weight,
            "score": score,
            "source": requirement.get("source"),
        }

        if status in ("MATCH", "FAIL", "UNAVAILABLE"):
            if status in ("MATCH", "FAIL", "UNAVAILABLE"):
                applicable_weight_sum += float(weight)
            if status in ("MATCH", "FAIL"):
                applicable_count += 1
            if status == "MATCH":
                matched_count += 1
                total_score += score
            if status == "FAIL":
                failed_requirements.append({"parameter": param_name, **parameters[param_name]})
            if status == "UNAVAILABLE":
                unavailable_requirements.append({"parameter": param_name, **parameters[param_name]})

    # include required_documents in score/accounting if present
    if "required_documents" in parameters:
        rd_status = parameters["required_documents"]["status"]
        rd_weight = float(parameters["required_documents"].get("weight", DEFAULT_PARAMETER_WEIGHT))
        applicable_weight_sum += rd_weight
        applicable_count += 1
        if rd_status == "MATCH":
            matched_count += 1
            total_score += float(parameters["required_documents"].get("score", 0.0))
        else:
            failed_requirements.append({"parameter": "required_documents", **parameters["required_documents"]})

    failed_count = len(failed_requirements)
    unavailable_count = len(unavailable_requirements)
    score = round((total_score / applicable_weight_sum) * 100, 2) if applicable_weight_sum > 0 else 0.0

    if missing_documents or failed_count > 0:
        policy_status = "NOT_ELIGIBLE"
    elif unavailable_count > 0:
        policy_status = "MANUAL_REVIEW"
    else:
        policy_status = "ELIGIBLE"

    return {
        "policy_compliance_score": score,
        "parameters_checked": len(parameters),
        "parameters_matched": matched_count,
        "parameters_failed": failed_count,
        "parameters_unavailable": unavailable_count,
        "parameters": parameters,
        "failed_requirements": failed_requirements,
        "unavailable_requirements": unavailable_requirements,
        "missing_documents": missing_documents,
        "policy_status": policy_status,
    }


def evaluate_generic(application: Dict[str, Any]) -> Dict[str, Any]:
    repo = make_repo_with_sample(application)
    try:
        retriever = PolicyRetriever()

        app_doc = repo.get_application(application["application_id"])
        loan_application = app_doc["loan_application"]
        candidate = dict(app_doc["candidate"])
        candidate["employment_duration_years"] = compute_employment_years(candidate.get("joining_date"))
        documents = app_doc.get("documents") or []

        structured = retriever.get_structured_requirements(
            loan_application["bank_name"], loan_application["loan_type"]
        )

        evaluation = _evaluate_dynamic_parameters(structured, loan_application, candidate, documents)

        evidence = retriever.get_evidence_clauses(
            loan_application["bank_name"],
            loan_application["loan_type"],
            query_text=f"{loan_application['loan_type']} eligibility requirements",
        )
        policy_sources = []
        seen = set()
        for item in evidence:
            src = {"document": item.get("document"), "page": item.get("page")}
            key = (src["document"], src["page"])
            if key not in seen:
                seen.add(key)
                policy_sources.append(src)

        result = {
            "application_id": application["application_id"],
            "bank_name": loan_application["bank_name"],
            "loan_type": loan_application["loan_type"],
            **evaluation,
            "policy_sources": policy_sources,
            "rag_status": "COMPLETED",
        }

        repo.save_policy_rag_result(application["application_id"], result, application)
        return result
    finally:
        repo.close()


if __name__ == "__main__":
    base_application = build_canonical_application(load_json_file(SAMPLE_PATH))
    output = evaluate_generic(base_application)
    print(json.dumps(output, indent=2))
