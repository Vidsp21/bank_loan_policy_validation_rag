"""
Environment-based configuration for the Policy Compliance RAG module.
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # Mongo
    MONGODB_URI: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
    MONGODB_DATABASE: str = os.getenv("MONGODB_DATABASE", "loan_processing")
    MONGODB_COLLECTION: str = os.getenv("MONGODB_COLLECTION", "applications")
    MONGODB_SERVER_SELECTION_TIMEOUT_MS: int = int(
        os.getenv("MONGODB_SERVER_SELECTION_TIMEOUT_MS", "3000")
    )
    MONGODB_CONNECT_TIMEOUT_MS: int = int(
        os.getenv("MONGODB_CONNECT_TIMEOUT_MS", "3000")
    )
    MONGODB_SOCKET_TIMEOUT_MS: int = int(
        os.getenv("MONGODB_SOCKET_TIMEOUT_MS", "5000")
    )

    # Chroma
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
    CHROMA_COLLECTION: str = os.getenv("CHROMA_COLLECTION", "policy_clauses")

    # Embeddings
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # Policy PDFs
    POLICY_DIR: str = os.getenv("POLICY_DIR", "./policies")

    # Retrieval
    TOP_K: int = int(os.getenv("TOP_K", "8"))

    # Local persistence
    LOCAL_JSON_PATH: str = os.getenv(
        "LOCAL_JSON_PATH",
        os.path.join(os.path.dirname(__file__), "sample_mongo_document_clean.json"),
    )


settings = Settings()
