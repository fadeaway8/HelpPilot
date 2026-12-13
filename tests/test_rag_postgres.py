"""Opt-in real pgvector/GIN/BM25/RRF integration in disposable schemas."""
import asyncio
import math
import os
import unittest
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import uuid

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.rag.config import RAGSettings
from app.rag.ingest import build_index
from app.rag.retriever import PostgresRetriever
from app.rag.schema import ensure_schema, validate_index


class Models:
    def embed(self, texts):
        return [[1.0, 0.0, 0.0] if 'wireless' in text else [0.0, 1.0, 0.0] for text in texts]

    def rerank(self, query, texts):
        return [10.0 if 'SKU-9021' in text else 0.0 for text in texts]


@unittest.skipUnless(os.getenv('TEST_POSTGRES_URI'), 'Set TEST_POSTGRES_URI to run pgvector hybrid integration tests.')
class PostgresRAGTests(unittest.IsolatedAsyncioTestCase):
    def _setupAsyncioRunner(self):
        self._asyncioRunner = asyncio.Runner(loop_factory=asyncio.SelectorEventLoop)

    async def asyncSetUp(self):
        uri = os.environ['TEST_POSTGRES_URI']
        self.admin = await psycopg.AsyncConnection.connect(uri, autocommit=True, row_factory=dict_row, prepare_threshold=None)
        self.addAsyncCleanup(self.admin.close)
        await self.admin.execute('CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public')
        self.schema = 'rag_test_' + uuid.uuid4().hex
        await self.admin.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(self.schema)))
        self.addAsyncCleanup(self.drop_schema)
        parts = urlsplit(uri)
        query = dict(parse_qsl(parts.query))
        query['options'] = '-csearch_path=' + self.schema + ',public'
        scoped_uri = urlunsplit(parts._replace(query=urlencode(query)))
        async def configure(conn):
            await conn.execute(sql.SQL('SET search_path TO {}, public').format(sql.Identifier(self.schema)))
        self.pool = AsyncConnectionPool(scoped_uri, min_size=1, max_size=4,
                                        kwargs={'autocommit': True, 'row_factory': dict_row, 'prepare_threshold': None},
                                        configure=configure, open=False)
        await self.pool.open(wait=True)
        self.addAsyncCleanup(self.pool.close)
        self.settings = RAGSettings(embedding_model='test-model', embedding_dim=3, top_k=2, recall_k=3)
        self.documents = [
            {'id': 'semantic', 'title': 'Wireless', 'text': 'wireless headphones and general accessories'},
            {'id': 'exact', 'title': '定制', 'text': 'SKU-9021 定制耳机不支持拆封退货。'},
            {'id': 'other', 'title': 'Other', 'text': 'ordinary unrelated policy'},
        ]
        await build_index(self.pool, self.settings, self.documents, Models())
        self.retriever = PostgresRetriever(self.pool, self.settings, Models())

    async def drop_schema(self):
        await self.admin.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(self.schema)))

    async def test_exact_sku_survives_vector_miss_and_rerank_promotes_it(self):
        baseline = await self.retriever.retrieve('wireless SKU-9021', mode='baseline', top_k=1)
        self.assertEqual(baseline[0]['doc_id'], 'semantic')
        results = await self.retriever.retrieve('wireless SKU-9021', top_k=1)
        self.assertEqual(results[0]['doc_id'], 'exact')
        self.assertGreater(results[0]['bm25_score'], 0)
        self.assertEqual(results[0]['rerank_score'], 10)

    async def test_bm25_and_rrf_match_hand_computed_scores(self):
        results = await self.retriever.retrieve('SKU-9021', mode='hybrid', top_k=3)
        exact = next(r for r in results if r['doc_id'] == 'exact')
        # The identifier and both identifier components each occur once and
        # have df=1. Compare the SQL score against the BM25 formula directly.
        async with self.pool.connection() as conn:
            cur = await conn.execute('SELECT token_count FROM knowledge_chunks WHERE doc_id = %s', ('exact',))
            length = (await cur.fetchone())['token_count']
            cur = await conn.execute('SELECT total_length::float / document_count AS avg FROM knowledge_index')
            avg = (await cur.fetchone())['avg']
        expected = 3 * math.log(1 + (3 - 1 + 0.5) / (1 + 0.5)) * 2.2 / (1 + 1.2 * (0.25 + 0.75 * length / avg))
        self.assertAlmostEqual(exact['bm25_score'], expected, places=6)
        # exact is first by vector distance (tie broken by id) and first BM25.
        self.assertAlmostEqual(exact['rrf_score'], 2 / 61, places=6)

    async def test_rebuild_is_idempotent_and_removes_stale_statistics(self):
        await build_index(self.pool, self.settings, self.documents[:1], Models())
        await build_index(self.pool, self.settings, self.documents[:1], Models())
        async with self.pool.connection() as conn:
            cur = await conn.execute('SELECT count(*) AS n FROM knowledge_chunks')
            self.assertEqual((await cur.fetchone())['n'], 1)
            cur = await conn.execute("SELECT count(*) AS n FROM knowledge_term_stats WHERE term = 'sku-9021'")
            self.assertEqual((await cur.fetchone())['n'], 0)
        await validate_index(self.pool, self.settings)

    async def test_existing_dimension_and_model_mismatch_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'dimension differs'):
            await ensure_schema(self.pool, RAGSettings(embedding_dim=4))
        with self.assertRaisesRegex(ValueError, 'different embedding'):
            await validate_index(self.pool, RAGSettings(embedding_model='wrong-model', embedding_dim=3))

    async def test_empty_keyword_query_keeps_vector_results(self):
        results = await self.retriever.retrieve('!!!', mode='hybrid')
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r['bm25_score'] is None for r in results))

    async def test_both_indexes_are_available_to_query_planner(self):
        async with self.pool.connection() as conn:
            async with conn.transaction():
                await conn.execute('SET LOCAL enable_seqscan = off')
                cur = await conn.execute("EXPLAIN SELECT id FROM knowledge_chunks WHERE tsv @@ to_tsquery('simple', '9021')")
                plan = '\n'.join(r['QUERY PLAN'] for r in await cur.fetchall())
                self.assertIn('idx_chunks_tsv_gin', plan)
                cur = await conn.execute("EXPLAIN SELECT id FROM knowledge_chunks ORDER BY embedding <=> '[1,0,0]'::vector LIMIT 2")
                plan = '\n'.join(r['QUERY PLAN'] for r in await cur.fetchall())
                self.assertIn('idx_chunks_embedding_hnsw', plan)


if __name__ == '__main__':
    unittest.main()
