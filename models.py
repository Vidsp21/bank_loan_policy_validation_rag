from typing import List, Dict, Optional, Any
from pydantic import BaseModel


class EvaluateRequest(BaseModel):
    application_id: str


class PolicySource(BaseModel):
    document: str
    page: Optional[int] = None


class PolicyRagResult(BaseModel):
    application_id: str
    bank_name: Optional[str] = None
    loan_type: Optional[str] = None
    policy_compliance_score: float
    parameters_checked: int
    parameters_matched: int
    parameters_failed: int
    parameters_unavailable: int
    parameters: Dict[str, Any]
    failed_requirements: List[Dict[str, Any]]
    missing_documents: List[str]
    policy_status: str
    manual_review_flags: List[Dict[str, Any]] = []
    policy_sources: List[Dict[str, Any]] = []
    tracked_candidate_fields: Dict[str, Any] = {}
    rag_status: str = "COMPLETED"
    error: Optional[str] = None
