"""Centralized JSON I/O helpers with explicit encoding handling."""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, Iterable, List

logger = logging.getLogger("policy_rag")


def load_json_file(path: str) -> Any:
    """
    Load JSON with deterministic encoding order to avoid Windows cp1252 issues.
    Tries UTF-8 first, then UTF-8 BOM, then a controlled legacy fallback.
    """
    encodings = ("utf-8", "utf-8-sig", "cp1252")
    last_error: Exception | None = None
    for enc in encodings:
        try:
            with open(path, "r", encoding=enc) as f:
                data = json.load(f)
            logger.info("Loaded JSON file path=%s encoding=%s", path, enc)
            return data
        except UnicodeDecodeError as e:
            last_error = e
            continue
        except json.JSONDecodeError as e:
            last_error = e
            continue
    raise ValueError(
        f"Unable to decode/parse JSON file at {path} with encodings={encodings}: {last_error}"
    )


def write_json_file(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info("Wrote JSON file path=%s encoding=utf-8", path)


def normalize_key(key: str) -> str:
    return "".join(ch for ch in (key or "").lower() if ch.isalnum())


def deep_get(node: Any, path: List[str]) -> Any:
    cur = node
    for segment in path:
        if not isinstance(cur, dict):
            return None
        nxt = None
        target = normalize_key(segment)
        for k, v in cur.items():
            if normalize_key(k) == target:
                nxt = v
                break
        if nxt is None:
            return None
        cur = nxt
    return cur


def iter_dict_nodes(node: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from iter_dict_nodes(value)
    elif isinstance(node, list):
        for item in node:
            yield from iter_dict_nodes(item)


def find_first_value(node: Any, aliases: List[str]) -> Any:
    alias_set = {normalize_key(a) for a in aliases}
    for d in iter_dict_nodes(node):
        for k, v in d.items():
            if normalize_key(k) in alias_set:
                if v in ("", "null", "None"):
                    return None
                return v
    return None
