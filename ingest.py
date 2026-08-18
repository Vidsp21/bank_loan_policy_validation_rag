"""
One-time (re-run whenever policies change) ingestion pipeline:

  1. Load every policy PDF with PyMuPDF.
  2. Deterministically extract eligibility rows / documents / rules (pdf_parser).
  3. Normalize eligibility rows into a structured requirements catalog
     (structured_extractor) -> saved as JSON. This catalog is what the rules
     engine evaluates against; it is built once, from the documents, never
     invented at request time.
  4. Chunk the same clauses and embed them into ChromaDB with metadata
     (bank, loan_type, parameter, source, page, policy_version) so the
     evaluate endpoint can retrieve human-readable policy evidence for the
     `policy_sources` field.

Run: python ingest.py
"""
import glob
import json
import os

import chromadb
from chromadb.utils import embedding_functions

from config import settings
from pdf_parser import load_policy_pdf
from structured_extractor import build_structured_requirements

CATALOG_PATH = os.path.join(os.path.dirname(__file__), "requirements_catalog.json")


def _catalog_key(bank: str, loan_type: str) -> str:
    return f"{(bank or '').upper()}|{(loan_type or '').upper()}"


def build_chunks(pd, structured):
    """Build (id, text, metadata) tuples for ChromaDB from one policy document."""
    bank = structured["bank"]
    loan_type = structured["loan_type"]
    version = structured["policy_year"]
    chunks = []

    def add(idx_suffix, text, parameter, page):
        chunks.append({
            "id": f"{pd.file_name}-{idx_suffix}",
            "text": text,
            "metadata": {
                "bank": bank or "UNKNOWN",
                "loan_type": loan_type or "UNKNOWN",
                "parameter": parameter,
                "source": pd.file_name,
                "page": page,
                "policy_version": version or "UNKNOWN",
            },
        })

    for i, row in enumerate(pd.eligibility_rows):
        text = f"{row['parameter']}: {row['requirement']}"
        add(f"elig-{i}", text, row["parameter"], row["page"])

    for i, d in enumerate(pd.required_documents):
        add(f"doc-{i}", f"Required document: {d['document']}", "required_documents", d["page"])

    for i, r in enumerate(pd.verification_rules):
        add(f"rule-{i}", r["rule_text"], "verification_rule", r["page"])

    for i, c in enumerate(pd.special_conditions):
        add(f"cond-{i}", c["text"], "special_condition", c["page"])

    return chunks


def main():
    os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=settings.EMBEDDING_MODEL
    )
    # Recreate collection fresh each ingest run
    try:
        client.delete_collection(settings.CHROMA_COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(
        name=settings.CHROMA_COLLECTION, embedding_function=embed_fn
    )

    catalog = {}
    pdf_paths = sorted(glob.glob(os.path.join(settings.POLICY_DIR, "*.pdf")))
    if not pdf_paths:
        raise SystemExit(f"No policy PDFs found in {settings.POLICY_DIR}")

    all_ids, all_docs, all_meta = [], [], []

    for path in pdf_paths:
        pd = load_policy_pdf(path)
        structured = build_structured_requirements(pd)
        key = _catalog_key(structured["bank"], structured["loan_type"])
        catalog[key] = structured

        chunks = build_chunks(pd, structured)
        for c in chunks:
            all_ids.append(c["id"])
            all_docs.append(c["text"])
            all_meta.append(c["metadata"])

        print(f"Ingested {path}: bank={structured['bank']} loan_type={structured['loan_type']} "
              f"({len(structured['parameters'])} parameters, {len(structured['loan_specific'])} loan-specific, "
              f"{len(structured['required_documents'])} documents)")

    if all_ids:
        collection.add(ids=all_ids, documents=all_docs, metadatas=all_meta)

    with open(CATALOG_PATH, "w") as f:
        json.dump(catalog, f, indent=2)

    print(f"\nStored {len(all_ids)} clause embeddings in ChromaDB collection "
          f"'{settings.CHROMA_COLLECTION}' at {settings.CHROMA_PERSIST_DIR}")
    print(f"Wrote structured requirements catalog -> {CATALOG_PATH} ({len(catalog)} bank/loan_type entries)")


if __name__ == "__main__":
    main()
