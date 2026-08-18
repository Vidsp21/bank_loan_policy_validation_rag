"""
Minimal MongoDB access layer. Only touches `policyRagResult`; never rewrites
other fields (e.g. the upstream RAG-1 `verificationResult` / OCR fields).
"""
import json
import os
from typing import Optional, Dict

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from config import settings


class ApplicationNotFoundError(Exception):
    pass


class MongoRepository:
    def __init__(self, uri: Optional[str] = None, database: Optional[str] = None,
                 collection: Optional[str] = None, client=None):
        # `client` allows dependency injection (e.g. mongomock) for local testing
        # without a live MongoDB instance. See test_local.py.
        self._client = client or MongoClient(uri or settings.MONGODB_URI)
        self._db = self._client[database or settings.MONGODB_DATABASE]
        self._collection = self._db[collection or settings.MONGODB_COLLECTION]
        self._local_json_path = os.getenv("LOCAL_JSON_PATH", settings.LOCAL_JSON_PATH)

    def get_application(self, application_id: str) -> Dict:
        try:
            doc = self._collection.find_one({"application_id": application_id})
        except PyMongoError as e:
            raise ConnectionError(f"MongoDB query failed: {e}") from e
        if not doc:
            raise ApplicationNotFoundError(f"No application found for application_id={application_id}")
        return doc

    def _sync_local_json(self, application_id: str, result: Dict, document: Optional[Dict] = None) -> None:
        if not self._local_json_path:
            return

        try:
            if document is not None and isinstance(document, dict):
                local_doc = dict(document)
            elif os.path.exists(self._local_json_path):
                with open(self._local_json_path, "r", encoding="utf-8") as f:
                    local_doc = json.load(f)
            else:
                local_doc = {}

            if not isinstance(local_doc, dict):
                local_doc = {}

            local_doc["application_id"] = application_id
            local_doc["policyRagResult"] = result
            with open(self._local_json_path, "w", encoding="utf-8") as f:
                json.dump(local_doc, f, indent=2)
        except Exception:
            # Non-fatal: local JSON sync should never break the MongoDB write.
            pass

    def save_policy_rag_result(self, application_id: str, result: Dict, document: Optional[Dict] = None) -> None:
        try:
            update_res = self._collection.update_one(
                {"application_id": application_id},
                {"$set": {"policyRagResult": result}},
            )
        except PyMongoError as e:
            raise ConnectionError(f"MongoDB write failed: {e}") from e

        if update_res.matched_count == 0 and document is None:
            raise ApplicationNotFoundError(f"No application found for application_id={application_id}")

        self._sync_local_json(application_id, result, document)

    def close(self):
        self._client.close()
