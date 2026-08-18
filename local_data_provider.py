"""Local JSON fallback provider for application documents."""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

from json_io import iter_dict_nodes, load_json_file, normalize_key, write_json_file

logger = logging.getLogger("policy_rag")

APPLICATION_ID_ALIASES = [
    "application_id",
    "applicationId",
    "app_id",
    "appId",
    "id",
]


def _get_application_id(node: Dict[str, Any]) -> Optional[str]:
    alias_norm = {normalize_key(a) for a in APPLICATION_ID_ALIASES}
    for key, value in node.items():
        if normalize_key(key) in alias_norm and value is not None:
            return str(value)
    return None


def _find_application_node(node: Any, application_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if isinstance(node, dict):
        node_id = _get_application_id(node)
        if application_id is None:
            if node_id is not None:
                return node
        elif node_id == application_id:
            return node

        for value in node.values():
            found = _find_application_node(value, application_id)
            if found is not None:
                return found

    if isinstance(node, list):
        for item in node:
            found = _find_application_node(item, application_id)
            if found is not None:
                return found

    return None


def _contains_application_id(node: Any, application_id: str) -> bool:
    if isinstance(node, dict):
        node_id = _get_application_id(node)
        if node_id == application_id:
            return True
        for value in node.values():
            if _contains_application_id(value, application_id):
                return True
    elif isinstance(node, list):
        for item in node:
            if _contains_application_id(item, application_id):
                return True
    return False


def _select_application_container(payload: Any, application_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if application_id is None:
        return _find_application_node(payload, None)

    if isinstance(payload, dict):
        # Prefer direct application documents.
        if _get_application_id(payload) == application_id:
            return payload

        # Prefer matching item inside nested lists (multi-application files).
        nested_match = _find_match_inside_lists(payload, application_id)
        if nested_match is not None:
            return nested_match

        # For single-application nested files, keep the full root object so
        # downstream normalization can use all nested sections.
        if _contains_application_id(payload, application_id):
            return payload

    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict) and _contains_application_id(item, application_id):
                return item

    return None


def _find_match_inside_lists(node: Any, application_id: str) -> Optional[Dict[str, Any]]:
    if isinstance(node, dict):
        for value in node.values():
            matched = _find_match_inside_lists(value, application_id)
            if matched is not None:
                return matched
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, dict) and _contains_application_id(item, application_id):
                return item
            matched = _find_match_inside_lists(item, application_id)
            if matched is not None:
                return matched
    return None


def load_application_from_json(path: str, application_id: Optional[str] = None) -> Dict[str, Any]:
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"Local JSON fallback path not found: {path}")

    payload = load_json_file(path)

    matched = _select_application_container(payload, application_id)
    if matched is not None:
        return matched

    raise KeyError(
        f"application_id={application_id} not found in local fallback JSON path={path}"
    )


def update_policy_result_in_json(path: str, application_id: str, policy_result: Dict[str, Any]) -> bool:
    if not path or not os.path.exists(path):
        logger.warning("Local JSON update skipped: file not found path=%s", path)
        return False

    payload = load_json_file(path)
    target = _find_application_node(payload, application_id)

    if target is None:
        if isinstance(payload, dict):
            # fallback for one-object files that do not store application_id yet
            payload["application_id"] = application_id
            payload["policyRagResult"] = policy_result
            write_json_file(path, payload)
            return True
        logger.warning("No application node found to update for application_id=%s path=%s", application_id, path)
        return False

    target["policyRagResult"] = policy_result
    write_json_file(path, payload)
    return True


def write_policy_result_to_document(document: Dict[str, Any], policy_result: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(document)
    out["policyRagResult"] = policy_result
    return out
