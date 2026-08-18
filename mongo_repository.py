"""
Minimal MongoDB access layer. Only touches `policyRagResult`; never rewrites
other fields (e.g. the upstream RAG-1 `verificationResult` / OCR fields).
"""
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

    def get_application(self, application_id: str) -> Dict:
        try:
            doc = self._collection.find_one({"application_id": application_id})
        except PyMongoError as e:
            raise ConnectionError(f"MongoDB query failed: {e}") from e
        if not doc:
            raise ApplicationNotFoundError(f"No application found for application_id={application_id}")
        return doc

    def save_policy_rag_result(self, application_id: str, result: Dict) -> None:
        try:
            update_res = self._collection.update_one(
                {"application_id": application_id},
                {"$set": {"policyRagResult": result}},
            )
        except PyMongoError as e:
            raise ConnectionError(f"MongoDB write failed: {e}") from e
        if update_res.matched_count == 0:
            raise ApplicationNotFoundError(f"No application found for application_id={application_id}")

    def close(self):
        self._client.close()
