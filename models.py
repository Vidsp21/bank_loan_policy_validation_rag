from typing import List, Dict, Optional, Any
from pydantic import BaseModel, ConfigDict


class EvaluateRequest(BaseModel):
    """
    Accepts BOTH supported shapes on POST /policy-rag/evaluate:
      1) Legacy:  {"application_id": "..."}
      2) C2:      {"schemaVersion": "1.0", "application": {...full inline data...}}
    `application_id` is optional at the model level because the C2 shape
    carries its id inside `application`; input_normalizer resolves it.
    `extra="allow"` lets any other C2 envelope fields pass through untouched
    so main.py can inspect the raw payload for inline application data.
    """
    model_config = ConfigDict(extra="allow")

    application_id: Optional[str] = None
    schemaVersion: Optional[str] = None
    application: Optional[Dict[str, Any]] = None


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
