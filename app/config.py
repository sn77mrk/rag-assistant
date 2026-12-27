"""All settings come from environment variables (or .env); defaults run fully locally with Ollama."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM: any OpenAI-compatible endpoint (Ollama, vLLM, Groq, OpenAI)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen3.5:4b"
    llm_reasoning_effort: str = ""          # sent only when set, e.g. "none", "low"
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 3
    llm_max_tokens: int = 512
    llm_temperature: float = 0.0

    # Embeddings / reranking: "sentence-transformers" (real) or "hashing" (offline, tests)
    embedding_backend: str = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_reranker: bool = True
    embedding_device: str = ""             # "" = auto (CUDA / Apple MPS / CPU), or "cpu"

    # Index
    index_dir: str = "./index"
    chunk_size: int = 800
    chunk_overlap: int = 100

    # Retrieval
    retrieval_mode: str = "hybrid"          # bm25 | dense | hybrid
    top_k: int = 5
    candidate_k: int = 30                   # candidates per retriever before fusion / reranking
    rrf_k: int = 60
    min_rerank_score: float = -3.0          # below this the answer pipeline abstains ("not in the documents")

    # Service
    api_keys: str = ""                      # comma-separated; empty = auth disabled (local dev)
    rate_limit_per_minute: int = 120
    answer_cache_size: int = 1024
    answer_cache_ttl_s: int = 600
    max_upload_mb: int = 20

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
