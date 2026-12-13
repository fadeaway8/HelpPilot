"""Lazy, serialized model inference; callers offload this work to threads."""
from threading import Lock


class LocalModels:
    def __init__(self, settings):
        self.settings = settings
        self._embedder = self._reranker = None
        self._embed_lock = Lock()
        self._rerank_lock = Lock()

    def embed(self, texts):
        with self._embed_lock:
            if self._embedder is None:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer(self.settings.embedding_model)
                dimension_getter = getattr(self._embedder, 'get_embedding_dimension', None)
                if dimension_getter is None:
                    dimension_getter = self._embedder.get_sentence_embedding_dimension
                actual = dimension_getter()
                if actual != self.settings.embedding_dim:
                    self._embedder = None
                    raise ValueError(f'Embedding dimension {actual} != RAG_EMBEDDING_DIM={self.settings.embedding_dim}.')
            return self._embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def rerank(self, query, texts):
        with self._rerank_lock:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(self.settings.rerank_model, max_length=self.settings.max_length)
            return self._reranker.predict([(query, text) for text in texts], show_progress_bar=False).tolist()
