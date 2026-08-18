"""
RAG retrieval layer. Responsible ONLY for retrieving policy knowledge:
  - the structured requirements catalog entry for (bank, loan_type), built
    deterministically at ingest time from the policy PDFs (see ingest.py)
  - a handful of the most relevant raw policy clauses from ChromaDB, filtered
    by bank + loan_type metadata, used purely as human-readable evidence
    (`policy_sources`) in the final response.

No eligibility comparison happens here (see rules_engine.py).
"""
import json
import os
from typing import Dict, List, Optional

import chromadb
from chromadb.utils import embedding_functions

from config import settings

CATALOG_PATH = os.path.join(os.path.dirname(__file__), "requirements_catalog.json")


class PolicyNotFoundError(Exception):
    pass


class PolicyRetriever:
    def __init__(self):
        if not os.path.exists(CATALOG_PATH):
            raise FileNotFoundError(
                f"{CATALOG_PATH} not found. Run `python ingest.py` first."
            )
        with open(CATALOG_PATH) as f:
            self._catalog: Dict[str, Dict] = json.load(f)

        # Evidence retrieval (ChromaDB + embedding model) is best-effort: if the
        # embedding model can't be loaded (e.g. no network) or the collection
        # hasn't been ingested yet, structured requirement evaluation still
        # works fully — only the human-readable `policy_sources` evidence
        # list degrades to empty.
        self._collection = None
        try:
            self._client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
            self._embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=settings.EMBEDDING_MODEL
            )
            self._collection = self._client.get_collection(
                settings.CHROMA_COLLECTION, embedding_function=self._embed_fn
            )
        except Exception as e:
            print(f"[policy_retriever] evidence retrieval unavailable: {e}")

    @staticmethod
    def _key(bank: str, loan_type: str) -> str:
        return f"{(bank or '').upper()}|{(loan_type or '').upper()}"

    def get_structured_requirements(self, bank: str, loan_type: str) -> Dict:
        key = self._key(bank, loan_type)
        entry = self._catalog.get(key)
        if entry is None:
            raise PolicyNotFoundError(
                f"No ingested policy found for bank='{bank}', loan_type='{loan_type}'. "
                f"Available: {list(self._catalog.keys())}"
            )
        return entry

    def get_evidence_clauses(self, bank: str, loan_type: str, query_text: str,
                              top_k: Optional[int] = None) -> List[Dict]:
        """Vector-search retrieval used only to surface human-readable evidence."""
        if self._collection is None:
            return []
        top_k = top_k or settings.TOP_K
        try:
            results = self._collection.query(
                query_texts=[query_text],
                n_results=top_k,
                where={"$and": [{"bank": (bank or "").upper()},
                                 {"loan_type": (loan_type or "").upper()}]},
            )
        except Exception:
            return []

        evidence = []
        metas = results.get("metadatas", [[]])[0]
        docs = results.get("documents", [[]])[0]
        for meta, text in zip(metas, docs):
            evidence.append({
                "document": meta.get("source"),
                "page": meta.get("page"),
                "parameter": meta.get("parameter"),
                "clause": text,
            })
        return evidence
