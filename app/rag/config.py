"""Settings shared by ingestion, the HTTP service, and evaluation."""
from dataclasses import dataclass, field
import math
import os

from helppilot import config


@dataclass(frozen=True)
class RAGSettings:
    backend: str = field(default_factory=lambda: os.getenv('RAG_BACKEND', 'auto'))
    embedding_model: str = field(default_factory=lambda: os.getenv('RAG_EMBEDDING_MODEL', config.EMBEDDING_MODEL))
    embedding_dim: int = field(default_factory=lambda: int(os.getenv('RAG_EMBEDDING_DIM', '384')))
    rerank_model: str = field(default_factory=lambda: os.getenv('RAG_RERANK_MODEL', config.RERANK_MODEL))
    recall_k: int = field(default_factory=lambda: int(os.getenv('RAG_RECALL_K', '20')))
    top_k: int = field(default_factory=lambda: int(os.getenv('RAG_TOP_K', '3')))
    rrf_k: int = field(default_factory=lambda: int(os.getenv('RAG_RRF_K', '60')))
    bm25_k1: float = field(default_factory=lambda: float(os.getenv('RAG_BM25_K1', '1.2')))
    bm25_b: float = field(default_factory=lambda: float(os.getenv('RAG_BM25_B', '0.75')))
    max_length: int = field(default_factory=lambda: int(os.getenv('RAG_RERANK_MAX_LENGTH', '512')))
    inference_concurrency: int = field(default_factory=lambda: int(os.getenv('RAG_INFERENCE_CONCURRENCY', '2')))
    timeout: float = field(default_factory=lambda: float(os.getenv('RAG_TIMEOUT', '120')))

    def __post_init__(self):
        if self.backend not in {'auto', 'postgres', 'chroma'}:
            raise ValueError('RAG_BACKEND must be auto, postgres or chroma.')
        if not 1 <= self.embedding_dim <= 2000:
            raise ValueError('RAG_EMBEDDING_DIM must be between 1 and 2000 (HNSW vector limit).')
        if not 1 <= self.top_k <= self.recall_k <= 200:
            raise ValueError('Require 1 <= RAG_TOP_K <= RAG_RECALL_K <= 200.')
        if min(self.rrf_k, self.max_length, self.inference_concurrency) < 1:
            raise ValueError('RRF constant, max length and inference concurrency must be positive.')
        if (not all(math.isfinite(v) for v in (self.bm25_k1, self.bm25_b, self.timeout))
                or self.bm25_k1 <= 0 or not 0 <= self.bm25_b <= 1 or self.timeout <= 0):
            raise ValueError('Invalid BM25 parameters or RAG_TIMEOUT.')

    def use_postgres(self, pool) -> bool:
        if self.backend == 'postgres' and pool is None:
            raise ValueError('RAG_BACKEND=postgres requires DB_URI.')
        return self.backend == 'postgres' or (self.backend == 'auto' and pool is not None)
