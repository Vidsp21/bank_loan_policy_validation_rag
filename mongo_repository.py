"""
Minimal MongoDB access layer. Only touches `policyRagResult`; never rewrites
other fields (e.g. the upstream RAG-1 `verificationResult` / OCR fields).
"""
import os
from typing import Optional, Dict, Any
import logging

from bson import ObjectId
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from config import settings
from local_data_provider import update_policy_result_in_json

logger = logging.getLogger("policy_rag")


class ApplicationNotFoundError(Exception):
    pass


class MongoRepository:
    def __init__(self, uri: Optional[str] = None, database: Optional[str] = None,
                 collection: Optional[str] = None, client=None):
        # `client` allows dependency injection (e.g. mongomock) for local testing
        # without a live MongoDB instance. See test_local.py.
        self._client = client or MongoClient(
            uri or settings.MONGODB_URI,
            serverSelectionTimeoutMS=settings.MONGODB_SERVER_SELECTION_TIMEOUT_MS,
            connectTimeoutMS=settings.MONGODB_CONNECT_TIMEOUT_MS,
            socketTimeoutMS=settings.MONGODB_SOCKET_TIMEOUT_MS,
        )
        self._db = self._client[database or settings.MONGODB_DATABASE]
        self._collection = self._db[collection or settings.MONGODB_COLLECTION]
        self._local_json_path = os.getenv("LOCAL_JSON_PATH", settings.LOCAL_JSON_PATH)

    def is_mongodb_available(self) -> bool:
        try:
            self._client.admin.command("ping")
            return True
        except Exception:
            return False

    def get_application(self, application_id: str) -> Dict:
        try:
            doc = None
            if ObjectId.is_valid(application_id):
                doc = self._collection.find_one({"_id": ObjectId(application_id)})
            if doc is None:
                # Keep support for older local/test documents that use a string
                # application_id instead of MongoDB's _id.
                doc = self._collection.find_one({"application_id": application_id})
        except PyMongoError as e:
            raise ConnectionError(f"MongoDB query failed: {e}") from e
        if not doc:
            raise ApplicationNotFoundError(f"No application found for application_id={application_id}")
        return doc

    def try_get_application(self, application_id: str) -> Optional[Dict[str, Any]]:
        """Best-effort MongoDB fetch used by fallback orchestration."""
        try:
            return self.get_application(application_id)
        except ApplicationNotFoundError:
            return None
        except Exception as e:
            logger.warning("MongoDB read unavailable for application_id=%s: %s", application_id, e)
            return None

    def update_policy_result_in_mongodb(self, application_id: str, result: Dict[str, Any]) -> bool:
        try:
            update_res = None
            if ObjectId.is_valid(application_id):
                update_res = self._collection.update_one(
                    {"_id": ObjectId(application_id)},
                    {"$set": {"policyRagResult": result}},
                )
            if not update_res or update_res.matched_count == 0:
                update_res = self._collection.update_one(
                    {"application_id": application_id},
                    {"$set": {"policyRagResult": result}},
                )
            return bool(update_res.matched_count > 0)
        except PyMongoError as e:
            logger.warning("MongoDB write unavailable for application_id=%s: %s", application_id, e)
            return False

    def save_policy_rag_result(self, application_id: str, result: Dict, document: Optional[Dict] = None) -> Dict[str, bool]:
        """
        Persist identical `policyRagResult` to both MongoDB and local JSON.
        Never raises due to one sink being unavailable.
        """
        mongo_updated = self.update_policy_result_in_mongodb(application_id, result)

        local_updated = False
        if self._local_json_path:
            try:
                local_updated = update_policy_result_in_json(
                    self._local_json_path, application_id, result
                )
            except Exception as e:
                logger.warning(
                    "Local JSON write failed for application_id=%s path=%s: %s",
                    application_id,
                    self._local_json_path,
                    e,
                )

        if not mongo_updated and document is not None:
            logger.info(
                "MongoDB update not applied for application_id=%s (missing doc or unavailable), local_updated=%s",
                application_id,
                local_updated,
            )
        return {"mongodb": mongo_updated, "local_json": local_updated}

    def close(self):
        self._client.close()
