"""
Local test script for the Policy Compliance RAG module. No live MongoDB is
required (uses mongomock, an in-memory MongoDB stand-in). ChromaDB evidence
retrieval requires the embedding model, which requires network access on
first run (see README) — if unavailable, the script still validates the
core deterministic evaluation using the structured requirements catalog.

Usage:
    python ingest.py        # builds requirements_catalog.json + chroma_store
    python test_local.py    # runs 3 sample scenarios end to end
"""
import json
import os

import mongomock

from input_normalizer import normalize_application
from json_io import deep_get
from json_io import load_json_file
from mongo_repository import MongoRepository
from policy_retriever import PolicyRetriever
from rules_engine import evaluate_application
from utils import compute_employment_years

SAMPLE_PATH = os.path.join(os.path.dirname(__file__), "sample_mongo_document_clean.json")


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


def run_case(label: str, application: dict):
    print(f"\n=== {label} ===")
    repo = make_repo_with_sample(application)
    retriever = PolicyRetriever()

    app_doc = repo.get_application(application["application_id"])
    loan_application = app_doc["loan_application"]
    candidate = dict(app_doc["candidate"])
    candidate["employment_duration_years"] = compute_employment_years(candidate.get("joining_date"))
    documents = app_doc["documents"]

    structured = retriever.get_structured_requirements(
        loan_application["bank_name"], loan_application["loan_type"]
    )
    evaluation = evaluate_application(structured, candidate, loan_application, documents)
    assert "weight" in evaluation["parameters"]["min_age"], "Each parameter needs a weight for final evaluation"

    result = {
        "application_id": application["application_id"],
        "bank_name": loan_application["bank_name"],
        "loan_type": loan_application["loan_type"],
        **evaluation,
        "rag_status": "COMPLETED",
    }
    repo.save_policy_rag_result(application["application_id"], result, application)

    saved = repo.get_application(application["application_id"])
    assert "policyRagResult" in saved
    assert "verification_result" in saved  # RAG-1 result untouched

    print(json.dumps(result, indent=2))
    repo.close()


if __name__ == "__main__":
    base_application = build_canonical_application(load_json_file(SAMPLE_PATH))

    # Scenario 1: eligible candidate (as-is sample)
    run_case("Scenario 1: Eligible personal loan applicant", base_application)

    # Scenario 2: income below policy minimum -> NOT_ELIGIBLE
    low_income = json.loads(json.dumps(base_application))
    low_income["application_id"] = "APP-2026-0002"
    low_income["candidate"]["monthly_income"] = 30000
    run_case("Scenario 2: Below minimum income", low_income)

    # Scenario 3: missing mandatory document -> NOT_ELIGIBLE regardless of score
    missing_doc = json.loads(json.dumps(base_application))
    missing_doc["application_id"] = "APP-2026-0003"
    missing_doc["documents"] = ["AADHAAR", "PAYSLIP", "BANK_STATEMENT"]  # no PAN
    run_case("Scenario 3: Missing mandatory document (PAN)", missing_doc)
