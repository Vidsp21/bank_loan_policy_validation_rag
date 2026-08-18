"""
Policy Compliance RAG module - FastAPI service.

Pipeline for POST /policy-rag/evaluate:
  application_id -> MongoDB -> policy retrieval (Chroma + structured catalog)
  -> deterministic comparison (rules_engine) -> policyRagResult -> MongoDB + local JSON -> JSON response

This module does NOT do OCR, verification/consistency checks (RAG-1's job),
authentication, or final loan-decision logic.
"""
import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from application_loader import load_application
from config import settings
from input_normalizer import normalize_application
from models import EvaluateRequest
from mongo_repository import MongoRepository
from policy_retriever import PolicyRetriever, PolicyNotFoundError
from rules_engine import evaluate_application

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("policy_rag")

app = FastAPI(title="Policy Compliance RAG", version="1.0.0")

_retriever: PolicyRetriever = None  # lazy-loaded singleton


def get_retriever() -> PolicyRetriever:
    global _retriever
    if _retriever is None:
        _retriever = PolicyRetriever()
    return _retriever


def build_error_result(application_id: str, bank_name, loan_type, message: str,
                       source: str, rag_status: str = "FAILED"):
    return {
        "application_id": application_id,
        "source": source,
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
        "manual_review_flags": [{"parameter": None, "reason": message}],
        "policy_sources": [],
        "tracked_candidate_fields": {},
        "rag_status": rag_status,
        "error": message,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/policy-rag/evaluate")
def evaluate(req: EvaluateRequest):
    application_id = req.application_id
    repo = MongoRepository()

    try:
        application, source = load_application(application_id, repo, settings.LOCAL_JSON_PATH)

        logger.info("Input source=%s application_id=%s", source, application_id)

        normalized = normalize_application(application, requested_application_id=application_id)
        loan_application = {
            "bank_name": normalized.get("bank_name"),
            "loan_type": normalized.get("loan_type"),
            "loan_amount": normalized.get("loan_amount"),
            "loan_tenure_months": normalized.get("loan_tenure_months"),
        }
        candidate = dict(normalized.get("candidate") or {})
        documents = normalized.get("documents") or []

        normalized_id = normalized.get("application_id") or application_id

        bank_name = loan_application.get("bank_name")
        loan_type = loan_application.get("loan_type")

        if not bank_name or not loan_type:
            result = build_error_result(
                normalized_id,
                bank_name,
                loan_type,
                "INPUT_INCOMPLETE: loan provider bank_name or loan_type missing",
                source,
                rag_status="INPUT_INCOMPLETE",
            )
            repo.save_policy_rag_result(normalized_id, result, application)
            return JSONResponse(status_code=200, content=result)


        try:
            retriever = get_retriever()
            structured_requirements = retriever.get_structured_requirements(bank_name, loan_type)
        except (FileNotFoundError, PolicyNotFoundError) as e:
            result = build_error_result(normalized_id, bank_name, loan_type, str(e), source)
            repo.save_policy_rag_result(normalized_id, result, application)
            return JSONResponse(status_code=200, content=result)

        evaluation = evaluate_application(structured_requirements, candidate, loan_application, documents)

        evidence = retriever.get_evidence_clauses(
            bank_name, loan_type,
            query_text=f"{loan_type} eligibility requirements income age credit score tenure documents",
        )
        policy_sources = [{"document": e["document"], "page": e["page"]} for e in evidence]
        seen = set()
        dedup_sources = []
        for s in policy_sources:
            k = (s["document"], s["page"])
            if k not in seen:
                seen.add(k)
                dedup_sources.append(s)

        result = {
            "application_id": normalized_id,
            "source": source,
            "bank_name": bank_name,
            "loan_type": loan_type,
            **evaluation,
            "policy_sources": dedup_sources,
            "rag_status": "COMPLETED",
            "error": None,
        }

        repo.save_policy_rag_result(normalized_id, result, application)
        return JSONResponse(status_code=200, content=result)

    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=f"Local fallback unavailable: {e}")
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Unhandled error evaluating application_id=%s", application_id)
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")
    finally:
        repo.close()
