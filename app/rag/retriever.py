"""GIN/BM25 + pgvector HNSW -> SQL RRF -> off-loop cross-encoder reranking."""
import asyncio
from concurrent.futures import TimeoutError as FutureTimeout
import math

from .config import RAGSettings
from .ingest import vector_literal
from .models import LocalModels
from .schema import validate_index
from .text import tokenize

# Materialize the bounded vector recall before assigning ranks; keeping the
# distance ORDER BY + LIMIT directly on the table permits HNSW index scans.
# GIN performs OR recall, while term counts and corpus statistics implement BM25
# (natural log IDF, k1 saturation, and b document-length normalization).
HYBRID_RRF_SQL = '''
WITH semantic_candidates AS MATERIALIZED (
    SELECT id, embedding <=> %(embedding)s::vector AS distance
    FROM knowledge_chunks ORDER BY embedding <=> %(embedding)s::vector LIMIT %(recall_k)s
), semantic_search AS (
    SELECT id, row_number() OVER (ORDER BY distance, id) AS rank FROM semantic_candidates
), keyword_scores AS (
    SELECT c.id, sum(
        ln(1.0 + (i.document_count - s.document_frequency + 0.5) / (s.document_frequency + 0.5))
        * (c.term_counts ->> q.term)::double precision * (%(k1)s + 1)
        / ((c.term_counts ->> q.term)::double precision + %(k1)s *
           (1 - %(b)s + %(b)s * c.token_count /
            NULLIF(i.total_length::double precision / i.document_count, 0)))
    ) AS bm25_score
    FROM knowledge_chunks c
    CROSS JOIN knowledge_index i
    JOIN unnest(%(terms)s::text[]) AS q(term) ON c.term_counts ? q.term
    JOIN knowledge_term_stats s ON s.term = q.term
    WHERE c.tsv @@ to_tsquery('simple', %(tsquery)s) AND i.singleton
    GROUP BY c.id
), keyword_candidates AS MATERIALIZED (
    SELECT id, bm25_score FROM keyword_scores ORDER BY bm25_score DESC, id LIMIT %(recall_k)s
), keyword_search AS (
    SELECT id, bm25_score, row_number() OVER (ORDER BY bm25_score DESC, id) AS rank
    FROM keyword_candidates
), fused AS (
    SELECT coalesce(s.id, k.id) AS id, k.bm25_score,
        coalesce(1.0 / (%(rrf_k)s + s.rank), 0.0) +
        coalesce(1.0 / (%(rrf_k)s + k.rank), 0.0) AS rrf_score
    FROM semantic_search s FULL OUTER JOIN keyword_search k ON s.id = k.id
)
SELECT c.id, c.doc_id, c.content, c.metadata, f.rrf_score, f.bm25_score
FROM fused f JOIN knowledge_chunks c ON c.id = f.id
ORDER BY f.rrf_score DESC, c.id LIMIT %(recall_k)s
'''

VECTOR_SQL = '''SELECT id, doc_id, content, metadata,
    1 - (embedding <=> %(embedding)s::vector) AS score
    FROM knowledge_chunks ORDER BY embedding <=> %(embedding)s::vector LIMIT %(top_k)s'''


def format_result(row):
    result = dict(row)
    result['text'] = result['content']
    result['title'] = result['metadata'].get('title', result['doc_id'])
    for key in ('rrf_score', 'bm25_score', 'rerank_score', 'score'):
        if result.get(key) is not None:
            result[key] = float(result[key])
    return result


class PostgresRetriever:
    def __init__(self, pool, settings=None, models=None):
        self.pool = pool
        self.settings = settings or RAGSettings()
        self.models = models or LocalModels(self.settings)
        self.loop = asyncio.get_running_loop()
        self._slots = asyncio.Semaphore(self.settings.inference_concurrency)

    async def _inference(self, func, *args):
        # Keep the slot occupied even if the request is cancelled: Python cannot
        # stop native inference already executing in a thread.
        await self._slots.acquire()
        try:
            task = asyncio.create_task(asyncio.to_thread(func, *args))
        except BaseException:
            self._slots.release()
            raise

        def finished(future):
            self._slots.release()
            if not future.cancelled():
                future.exception()  # consume errors if the requesting task was cancelled
        task.add_done_callback(finished)
        return await asyncio.shield(task)

    async def retrieve(self, query, *, mode='hybrid_rerank', top_k=None, query_embedding=None):
        if mode not in {'baseline', 'hybrid', 'hybrid_rerank'}:
            raise ValueError('mode must be baseline, hybrid or hybrid_rerank.')
        top_k = self.settings.top_k if top_k is None else top_k
        if not 1 <= top_k <= self.settings.recall_k:
            raise ValueError('top_k must be between 1 and recall_k.')
        if not query.strip():
            return []
        async with asyncio.timeout(self.settings.timeout):
            return await self._retrieve(query, mode, top_k, query_embedding)

    async def _retrieve(self, query, mode, top_k, query_embedding=None):
        await validate_index(self.pool, self.settings)
        embedding = query_embedding if query_embedding is not None else (await self._inference(self.models.embed, [query]))[0]
        params = {'embedding': vector_literal(embedding, self.settings.embedding_dim), 'top_k': top_k}
        if mode != 'baseline':
            terms = sorted(set(await asyncio.to_thread(tokenize, query)))
            params.update(terms=terms, tsquery=' | '.join(f"'{t}'" for t in terms),
                          recall_k=self.settings.recall_k, rrf_k=self.settings.rrf_k,
                          k1=self.settings.bm25_k1, b=self.settings.bm25_b)
        async with self.pool.connection() as conn:
            # A repeatable snapshot keeps the manifest and the candidate query
            # consistent if an explicit rebuild commits between statements.
            async with conn.transaction():
                await conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
                cur = await conn.execute('SELECT embedding_model, embedding_dim FROM knowledge_index WHERE singleton')
                manifest = await cur.fetchone()
                if manifest is None or (manifest['embedding_model'], manifest['embedding_dim']) != (self.settings.embedding_model, self.settings.embedding_dim):
                    raise ValueError('Knowledge index changed embedding configuration; rebuild/restart with matching settings.')
                # Bound database time independently of Python task cancellation.
                await conn.execute("SELECT set_config('statement_timeout', %s, true)", (str(int(self.settings.timeout * 1000)),))
                await conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(max(40, self.settings.recall_k)),))
                cur = await conn.execute(VECTOR_SQL if mode == 'baseline' else HYBRID_RRF_SQL, params)
                candidates = [format_result(row) for row in await cur.fetchall()]
        if not candidates or mode == 'baseline':
            return candidates
        if mode == 'hybrid_rerank':
            has_cjk = any('\u4e00' <= ch <= '\u9fff' for ch in query)
            english_only_reranker = (
                isinstance(self.models, LocalModels)
                and 'ms-marco-' in self.settings.rerank_model.lower()
            )
            if has_cjk and english_only_reranker:
                # English-only MS-MARCO cross-encoders score CJK tokens unreliably;
                # keep SQL RRF (vector + jieba BM25) unless a multilingual reranker is configured.
                for row in candidates:
                    row['score'] = row['rrf_score']
            else:
                scores = await self._inference(self.models.rerank, query, [r['content'] for r in candidates])
                if len(scores) != len(candidates) or not all(math.isfinite(float(s)) for s in scores):
                    raise ValueError('Reranker must return one finite score per candidate.')
                for row, score in zip(candidates, scores):
                    row['rerank_score'] = row['score'] = float(score)
                candidates.sort(key=lambda r: (-r['rerank_score'], -r['rrf_score'], r['id']))
        else:
            for row in candidates:
                row['score'] = row['rrf_score']
        return candidates[:top_k]

    def retrieve_from_thread(self, query):
        """Bridge the existing synchronous LangGraph solver to its service pool."""
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is self.loop:
            raise RuntimeError('retrieve_from_thread must run in a solver worker thread.')
        future = asyncio.run_coroutine_threadsafe(self.retrieve(query), self.loop)
        try:
            return future.result(timeout=self.settings.timeout + 5)
        except FutureTimeout:
            future.cancel()
            raise TimeoutError('PostgreSQL retrieval timed out.') from None


async def hybrid_search_and_rerank(pool, query, query_embedding=None, recall_k=20, top_k=3):
    """Convenience entry point; services should reuse a PostgresRetriever instance.

    Any supplied embedding must come from the configured embedding model.
    """
    return await PostgresRetriever(pool, RAGSettings(recall_k=recall_k, top_k=top_k)).retrieve(query, query_embedding=query_embedding)
