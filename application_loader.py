"""Application loading orchestration: MongoDB primary, local JSON fallback."""
from __future__ import annotations

import logging
from typing import Dict, Tuple

from local_data_provider import load_application_from_json
from mongo_repository import MongoRepository

logger = logging.getLogger("policy_rag")


def load_application(application_id: str, repo: MongoRepository, local_path: str) -> Tuple[Dict, str]:
    try:
        doc = repo.get_application(application_id)
        logger.info("application lookup source=mongodb application_id=%s", application_id)
        return doc, "mongodb"
    except Exception as e:
        logger.warning("MongoDB unavailable or application not found for application_id=%s: %s", application_id, e)

    doc = load_application_from_json(local_path, application_id)
    logger.info("application lookup source=local_fallback application_id=%s", application_id)
    return doc, "local_fallback"
