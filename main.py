"""
Policy Compliance RAG module - FastAPI service.

Pipeline for POST /policy-rag/evaluate:
  input (application_id, or a full C2 inline application payload)
  -> MongoDB / local JSON (id-based) or the request body itself (C2 inline)
  -> policy retrieval (Chroma + structured catalog)
  -> deterministic comparison (rules_engine) -> policyRagResult -> MongoDB + local JSON -> JSON response

This module does NOT do OCR, verification/consistency checks (RAG-1's job),
authentication, or final loan-decision logic. It also does NOT call or
depend on Risk Detection (downstream of this service).
"""
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from application_loader import load_application
from config import settings
from input_normalizer import normalize_application
from mongo_repository import MongoRepository
from policy_retriever import PolicyRetriever, PolicyNotFoundError
from rules_engine import evaluate_application

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("policy_rag")

app = FastAPI(title="Policy Compliance RAG", version="1.0.0")

ENGINE_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0"
ALLOWED_RAG_STATUSES = {"COMPLETED", "PARTIAL", "INPUT_INCOMPLETE", "POLICY_NOT_FOUND", "FAILED"}

_retriever: PolicyRetriever = None  # lazy-loaded singleton


def get_retriever() -> PolicyRetriever:
    global _retriever
    if _retriever is None:
        _retriever = PolicyRetriever()
    return _retriever


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _metadata() -> Dict[str, str]:
    return {"engineVersion": ENGINE_VERSION, "evaluatedAt": _now_iso()}


def _has_inline_application_data(payload: Dict[str, Any]) -> bool:
    """
    True when the request body itself carries the application data (the C2
    shape: {"schemaVersion": "...", "application": {"loanApplication": {...},
    "candidate": {...}, ...}}), as opposed to a bare {"application_id": "..."}
    reference that must be resolved via MongoDB/local JSON.
    """
    app_node = payload.get("application")
    if not isinstance(app_node, dict):
        return False
    return any(
        key in app_node
        for key in ("loanApplication", "loan_application", "candidate", "documents")
    )


def build_error_result(application_id: Optional[str], bank_name, loan_type, message: str,
                       source: Optional[str], rag_status: str = "FAILED",
                       policy_status: str = "MANUAL_REVIEW"):
    assert rag_status in ALLOWED_RAG_STATUSES
    return {
        "schemaVersion": SCHEMA_VERSION,
        "application_id": application_id,
        "source": source,
        "bank_name": bank_name,
        "loan_type": loan_type,
        "policy_compliance_score": 0,
        "score_scale": 100,
        "score_type": "COMPLIANCE",
        "parameters_checked": 0,
        "parameters_matched": 0,
        "parameters_failed": 0,
        "parameters_unavailable": 0,
        "parameters": {},
        "failed_requirements": [],
        "missing_documents": [],
        "policy_status": policy_status,
        "manual_review_flags": [{"parameter": None, "reason": message}] if policy_status == "MANUAL_REVIEW" else [],
        "policy_sources": [],
        "tracked_candidate_fields": {},
        "rag_status": rag_status,
        "error": message,
        "metadata": _metadata(),
    }


@app.get("/health")
def health():
    repo = None
    mongodb_available = False
    try:
        repo = MongoRepository()
        mongodb_available = repo.is_mongodb_available()
    except Exception:
        logger.warning("MongoDB health check could not initialize the client")
    finally:
        if repo is not None:
            repo.close()
    return {
        "status": "ok",
        "mongodb": {
            "configured": bool(os.getenv("MONGODB_URI")),
            "available": mongodb_available,
        },
    }


@app.post("/policy-rag/evaluate")
async def evaluate(request: Request):
    # Parse the body ourselves (rather than a strict pydantic model) so both
    # the legacy {"application_id": "..."} shape and the full C2 envelope are
    # accepted, and so a genuinely malformed/empty body degrades to a
    # structured FAILED response instead of a bare 4xx.
    try:
        raw_body: Any = await request.json()
    except Exception as e:
        result = build_error_result(None, None, None,
                                    f"malformed request body: could not parse JSON ({e})",
                                    source=None, rag_status="FAILED")
        return JSONResponse(status_code=200, content=result)

    if not isinstance(raw_body, dict):
        result = build_error_result(None, None, None,
                                    "malformed request body: expected a JSON object",
                                    source=None, rag_status="FAILED")
        return JSONResponse(status_code=200, content=result)

    application_id = raw_body.get("application_id") or raw_body.get("applicationId")
    inline_data = _has_inline_application_data(raw_body)

    if not application_id and not inline_data:
        result = build_error_result(None, None, None,
                                    "malformed request: no application_id and no inline application data provided",
                                    source=None, rag_status="FAILED")
        return JSONResponse(status_code=200, content=result)

    repo = MongoRepository()
    application: Optional[Dict[str, Any]] = None
    source: Optional[str] = None

    try:
        try:
            if inline_data:
                # C2 sent the assembled application data directly; no DB read
                # needed for input (MongoDB/local JSON remain the persistence
                # sinks for the result, per requirement #2).
                application = raw_body
                source = "request"
            else:
                application, source = load_application(application_id, repo, settings.LOCAL_JSON_PATH)
        except Exception as e:
            logger.warning("Unable to load application_id=%s: %s", application_id, e)
            result = build_error_result(application_id, None, None,
                                        f"unable to load application data: {e}",
                                        source=None, rag_status="FAILED")
            return JSONResponse(status_code=200, content=result)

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
        document_meta = normalized.get("document_meta") or {}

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
            result = build_error_result(normalized_id, bank_name, loan_type, str(e), source,
                                        rag_status="POLICY_NOT_FOUND")
            repo.save_policy_rag_result(normalized_id, result, application)
            return JSONResponse(status_code=200, content=result)

        evaluation = evaluate_application(structured_requirements, candidate, loan_application,
                                          documents, document_meta)

        evidence_degraded = retriever._collection is None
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
            "schemaVersion": SCHEMA_VERSION,
            "application_id": normalized_id,
            "source": source,
            "bank_name": bank_name,
            "loan_type": loan_type,
            "score_scale": 100,
            "score_type": "COMPLIANCE",
            **evaluation,
            "policy_sources": dedup_sources,
            "rag_status": "PARTIAL" if evidence_degraded else "COMPLETED",
            "error": None,
            "metadata": _metadata(),
        }

        repo.save_policy_rag_result(normalized_id, result, application)
        return JSONResponse(status_code=200, content=result)

    except Exception as e:
        # Never turn an unexpected system error into a fabricated score/status;
        # surface it explicitly as FAILED with a structured error instead.
        logger.exception("Unhandled error evaluating application_id=%s", application_id)
        result = build_error_result(application_id, None, None, f"internal error: {e}",
                                    source, rag_status="FAILED")
        try:
            if application_id:
                repo.save_policy_rag_result(application_id, result, application)
        except Exception:
            logger.exception("Failed to persist FAILED result for application_id=%s", application_id)
        return JSONResponse(status_code=200, content=result)
    finally:
        repo.close()
