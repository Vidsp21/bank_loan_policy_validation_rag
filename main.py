"""
Policy Compliance RAG module - FastAPI service.

Pipeline for POST /policy-rag/evaluate:
  application_id -> MongoDB -> policy retrieval (Chroma + structured catalog)
  -> deterministic comparison (rules_engine) -> policyRagResult -> MongoDB -> JSON response

This module does NOT do OCR, verification/consistency checks (RAG-1's job),
authentication, or final loan-decision logic.
"""
import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from models import EvaluateRequest
from mongo_repository import MongoRepository, ApplicationNotFoundError
from policy_retriever import PolicyRetriever, PolicyNotFoundError
from rules_engine import evaluate_application
from utils import compute_employment_years

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("policy_rag")

app = FastAPI(title="Policy Compliance RAG", version="1.0.0")

_retriever: PolicyRetriever = None  # lazy-loaded singleton


def get_retriever() -> PolicyRetriever:
    global _retriever
    if _retriever is None:
        _retriever = PolicyRetriever()
    return _retriever


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/policy-rag/evaluate")
def evaluate(req: EvaluateRequest):
    application_id = req.application_id
    repo = MongoRepository()

    try:
        try:
            application = repo.get_application(application_id)
        except ApplicationNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))

        loan_application = application.get("loan_application") or {}
        candidate = dict(application.get("candidate") or {})
        documents = application.get("documents") or []

        bank_name = loan_application.get("bank_name")
        loan_type = loan_application.get("loan_type")

        if not bank_name or not loan_type:
            result = {
                "application_id": application_id,
                "bank_name": bank_name,
                "loan_type": loan_type,
                "policy_compliance_score": 0,
                "parameters_checked": 0,
                "parameters_matched": 0,
                "parameters_failed": 0,
                "parameters_unavailable": 0,
                "parameters": {},
                "failed_requirements": [],
                "missing_documents": [],
                "policy_status": "MANUAL_REVIEW",
                "manual_review_flags": [{"parameter": None,
                                          "reason": "bank_name or loan_type missing from application"}],
                "policy_sources": [],
                "rag_status": "FAILED",
                "error": "loan_application.bank_name or loan_application.loan_type missing",
            }
            repo.save_policy_rag_result(application_id, result)
            return JSONResponse(status_code=200, content=result)

        # Fill in derivable candidate facts (never guessed, only computed from
        # existing fields) before evaluation.
        if candidate.get("employment_duration_years") is None:
            candidate["employment_duration_years"] = compute_employment_years(
                candidate.get("joining_date")
            )

        try:
            retriever = get_retriever()
            structured_requirements = retriever.get_structured_requirements(bank_name, loan_type)
        except (FileNotFoundError, PolicyNotFoundError) as e:
            result = {
                "application_id": application_id,
                "bank_name": bank_name,
                "loan_type": loan_type,
                "policy_compliance_score": 0,
                "parameters_checked": 0,
                "parameters_matched": 0,
                "parameters_failed": 0,
                "parameters_unavailable": 0,
                "parameters": {},
                "failed_requirements": [],
                "missing_documents": [],
                "policy_status": "MANUAL_REVIEW",
                "manual_review_flags": [{"parameter": None, "reason": str(e)}],
                "policy_sources": [],
                "rag_status": "FAILED",
                "error": str(e),
            }
            repo.save_policy_rag_result(application_id, result)
            return JSONResponse(status_code=200, content=result)

        evaluation = evaluate_application(structured_requirements, candidate, loan_application, documents)

        evidence = retriever.get_evidence_clauses(
            bank_name, loan_type,
            query_text=f"{loan_type} eligibility requirements income age credit score tenure documents",
        )
        policy_sources = [{"document": e["document"], "page": e["page"]} for e in evidence]
        # de-duplicate while preserving order
        seen = set()
        dedup_sources = []
        for s in policy_sources:
            k = (s["document"], s["page"])
            if k not in seen:
                seen.add(k)
                dedup_sources.append(s)

        result = {
            "application_id": application_id,
            "bank_name": bank_name,
            "loan_type": loan_type,
            **evaluation,
            "policy_sources": dedup_sources,
            "rag_status": "COMPLETED",
            "error": None,
        }

        repo.save_policy_rag_result(application_id, result)
        return JSONResponse(status_code=200, content=result)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Unhandled error evaluating application_id=%s", application_id)
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")
    finally:
        repo.close()
