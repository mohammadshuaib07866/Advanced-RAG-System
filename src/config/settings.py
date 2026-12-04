from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from math import isfinite
from pathlib import Path

from dotenv import load_dotenv

# src/ai_module/config.py -> parents[2] = project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

VALID_VECTOR_DBS = {"faiss", "pinecone"}
VALID_RERANKERS = {"cross-encoder"}
VALID_LLM_PROVIDERS = {"openai", "groq", "google"}          # NAYA
VALID_EMBEDDING_PROVIDERS = {"openai", "google"}            # NAYA (groq embeddings nahi deta)


# ---------- helper functions ----------
def _get_str(name: str, default: str = "") -> str:
    """Env se string padho; khali ho to default do."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None


# ---------- main settings ----------
@dataclass(frozen=True)
class Settings:
    """Typed application configuration and validation."""

    # folders
    PROJECT_ROOT: Path = PROJECT_ROOT
    DOCUMENT_DIR: Path = PROJECT_ROOT / "data" / "documents"
    EVALUATION_DIR: Path = PROJECT_ROOT / "data" / "evaluation"
    VECTORSTORE_DIR: Path = PROJECT_ROOT / "vectorstore"
    FAISS_DIR: Path = PROJECT_ROOT / "vectorstore" / "faiss"
    DOC_STORE_PATH: Path = PROJECT_ROOT / "vectorstore" / "doc_store.json"

    # ===== NAYE FIELDS: kaunsi company ka model use karna hai =====
    LLM_PROVIDER: str = field(default_factory=lambda: _get_str("LLM_PROVIDER", "openai").lower())
    EMBEDDING_PROVIDER: str = field(default_factory=lambda: _get_str("EMBEDDING_PROVIDER", "openai").lower())

    # shared LLM setting
    LLM_TEMPERATURE: float = field(default_factory=lambda: _get_float("LLM_TEMPERATURE", 0.0))

    # OpenAI
    OPENAI_API_KEY: str = field(default_factory=lambda: _get_str("OPENAI_API_KEY"), repr=False)
    OPENAI_CHAT_MODEL: str = field(default_factory=lambda: _get_str("OPENAI_CHAT_MODEL", "gpt-4o-mini"))
    OPENAI_EMBEDDING_MODEL: str = field(
        default_factory=lambda: _get_str("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )

    # Groq
    GROQ_API_KEY: str = field(default_factory=lambda: _get_str("GROQ_API_KEY"), repr=False)
    GROQ_CHAT_MODEL: str = field(default_factory=lambda: _get_str("GROQ_CHAT_MODEL"))

    # Google
    GOOGLE_API_KEY: str = field(default_factory=lambda: _get_str("GOOGLE_API_KEY"), repr=False)
    GOOGLE_CHAT_MODEL: str = field(default_factory=lambda: _get_str("GOOGLE_CHAT_MODEL"))
    GOOGLE_EMBEDDING_MODEL: str = field(default_factory=lambda: _get_str("GOOGLE_EMBEDDING_MODEL"))

    # vector DB
    VECTOR_DB: str = field(default_factory=lambda: _get_str("VECTOR_DB", "faiss").lower())
    PINECONE_API_KEY: str = field(default_factory=lambda: _get_str("PINECONE_API_KEY"), repr=False)
    PINECONE_INDEX_NAME: str = field(default_factory=lambda: _get_str("PINECONE_INDEX_NAME", "default"))
    PINECONE_NAMESPACE: str = field(default_factory=lambda: _get_str("PINECONE_NAMESPACE", "default"))

    # chunking
    PARENT_CHUNK_SIZE: int = field(default_factory=lambda: _get_int("PARENT_CHUNK_SIZE", 1600))
    PARENT_CHUNK_OVERLAP: int = field(default_factory=lambda: _get_int("PARENT_CHUNK_OVERLAP", 200))
    CHILD_CHUNK_SIZE: int = field(default_factory=lambda: _get_int("CHILD_CHUNK_SIZE", 400))
    CHILD_CHUNK_OVERLAP: int = field(default_factory=lambda: _get_int("CHILD_CHUNK_OVERLAP", 60))

    # retrieval
    NUM_QUERY_VARIANTS: int = field(default_factory=lambda: _get_int("NUM_QUERY_VARIANTS", 3))
    VECTOR_TOP_K: int = field(default_factory=lambda: _get_int("VECTOR_TOP_K", 6))
    BM25_TOP_K: int = field(default_factory=lambda: _get_int("BM25_TOP_K", 6))
    HYBRID_TOP_K: int = field(default_factory=lambda: _get_int("HYBRID_TOP_K", 10))
    RERANK_TOP_K: int = field(default_factory=lambda: _get_int("RERANK_TOP_K", 4))
    MIN_RERANK_SCORE: float = field(default_factory=lambda: _get_float("MIN_RERANK_SCORE", -4.0))
    MAX_CONTEXT_CHARS: int = field(default_factory=lambda: _get_int("MAX_CONTEXT_CHARS", 8000))

    # reranker
    RERANKER: str = field(default_factory=lambda: _get_str("RERANKER", "cross-encoder").lower())
    CROSS_ENCODER_MODEL: str = field(
        default_factory=lambda: _get_str("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )

    # memory
    MEMORY_WINDOW: int = field(default_factory=lambda: _get_int("MEMORY_WINDOW", 4))

    # ---------- validation ----------
    def validate(self) -> None:
        """Galat config ho to turant clear error do."""
        if self.VECTOR_DB not in VALID_VECTOR_DBS:
            raise ValueError(f"VECTOR_DB must be one of {sorted(VALID_VECTOR_DBS)}, got {self.VECTOR_DB!r}")
        if self.RERANKER not in VALID_RERANKERS:
            raise ValueError(f"RERANKER must be one of {sorted(VALID_RERANKERS)}, got {self.RERANKER!r}")

        # NAYE CHECKS
        if self.LLM_PROVIDER not in VALID_LLM_PROVIDERS:
            raise ValueError(
                f"LLM_PROVIDER must be one of {sorted(VALID_LLM_PROVIDERS)}, got {self.LLM_PROVIDER!r}"
            )
        if self.EMBEDDING_PROVIDER not in VALID_EMBEDDING_PROVIDERS:
            raise ValueError(
                f"EMBEDDING_PROVIDER must be one of {sorted(VALID_EMBEDDING_PROVIDERS)}, "
                f"got {self.EMBEDDING_PROVIDER!r}"
            )

        positive_ints = {
            "PARENT_CHUNK_SIZE": self.PARENT_CHUNK_SIZE,
            "CHILD_CHUNK_SIZE": self.CHILD_CHUNK_SIZE,
            "NUM_QUERY_VARIANTS": self.NUM_QUERY_VARIANTS,
            "VECTOR_TOP_K": self.VECTOR_TOP_K,
            "BM25_TOP_K": self.BM25_TOP_K,
            "HYBRID_TOP_K": self.HYBRID_TOP_K,
            "RERANK_TOP_K": self.RERANK_TOP_K,
            "MAX_CONTEXT_CHARS": self.MAX_CONTEXT_CHARS,
        }
        for name, value in positive_ints.items():
            if value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")

        if self.MEMORY_WINDOW < 0:
            raise ValueError("MEMORY_WINDOW must be >= 0")

        if not 0 <= self.PARENT_CHUNK_OVERLAP < self.PARENT_CHUNK_SIZE:
            raise ValueError("PARENT_CHUNK_OVERLAP must be >= 0 and < PARENT_CHUNK_SIZE")
        if not 0 <= self.CHILD_CHUNK_OVERLAP < self.CHILD_CHUNK_SIZE:
            raise ValueError("CHILD_CHUNK_OVERLAP must be >= 0 and < CHILD_CHUNK_SIZE")
        if self.CHILD_CHUNK_SIZE >= self.PARENT_CHUNK_SIZE:
            raise ValueError("CHILD_CHUNK_SIZE must be smaller than PARENT_CHUNK_SIZE")

        if self.RERANK_TOP_K > self.HYBRID_TOP_K:
            raise ValueError("RERANK_TOP_K cannot be larger than HYBRID_TOP_K")

        if not isfinite(self.MIN_RERANK_SCORE):
            raise ValueError("MIN_RERANK_SCORE must be a finite number")
        if not 0.0 <= self.LLM_TEMPERATURE <= 2.0:
            raise ValueError("LLM_TEMPERATURE must be between 0 and 2")

        if self.VECTOR_DB == "pinecone" and not self.PINECONE_API_KEY:
            raise ValueError("PINECONE_API_KEY is required when VECTOR_DB=pinecone")

    def check_openai_key(self) -> None:
        if not self.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is missing. Add it to your .env file.")

    def check_groq_key(self) -> None:
        if not self.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")

    def check_google_key(self) -> None:
        if not self.GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is missing. Add it to your .env file.")

    def ensure_directories(self) -> None:
        """Zaruri folders bana do agar nahi hain."""
        for folder in (self.DOCUMENT_DIR, self.EVALUATION_DIR, self.VECTORSTORE_DIR, self.FAISS_DIR):
            folder.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Settings ek hi baar banao, validate karo, aur reuse karo."""
    settings = Settings()
    settings.validate()
    settings.ensure_directories()
    return settings