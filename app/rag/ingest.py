"""Explicit, atomic rebuild: python -m app.rag.ingest [--documents kb.json]."""
import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path

from psycopg.types.json import Jsonb

from app.core.config import BackendSettings
from app.core.persistence import open_checkpointer, selector_loop_factory
from helppilot.kb_docs import KB_DOCS
from .config import RAGSettings
from .models import LocalModels
from .schema import INDEX_LOCK_ID, ensure_schema
from .text import chunk_text, tokenize


def prepare_chunks(documents, *, max_chars: int = 350, overlap_chars: int = 60):
    rows, ids = [], set()
    for doc in documents:
        if not all(isinstance(doc.get(key), str) and doc[key].strip() for key in ('id', 'title', 'text')):
            raise ValueError('Each document requires nonempty string id, title and text.')
        if doc['id'] in ids:
            raise ValueError(f"Duplicate document id: {doc['id']}")
        ids.add(doc['id'])
        for i, content in enumerate(chunk_text(doc['text'], max_chars=max_chars, overlap_chars=overlap_chars)):
            tokens = tokenize(content)
            if not tokens:
                continue
            rows.append({
                'id': f"{doc['id']}::{i}", 'doc_id': doc['id'], 'content': content,
                'content_segmented': ' '.join(tokens), 'term_counts': dict(Counter(tokens)),
                'token_count': len(tokens), 'metadata': {'title': doc['title'], 'chunk': i},
            })
    if not rows:
        raise ValueError('Refusing to replace the knowledge index with an empty corpus.')
    return rows


def vector_literal(vector, dimension):
    import math
    if len(vector) != dimension or not all(math.isfinite(float(v)) for v in vector):
        raise ValueError('Embedding must contain the configured number of finite values.')
    if not any(float(v) != 0 for v in vector):
        raise ValueError('Zero vectors cannot be indexed with cosine HNSW.')
    return '[' + ','.join(str(float(v)) for v in vector) + ']'


async def build_index(pool, settings, documents=None, models=None):
    rows = await asyncio.to_thread(prepare_chunks, KB_DOCS if documents is None else documents)
    models = models or LocalModels(settings)
    # Embed/validate before opening the write transaction. Readers see either the
    # complete old corpus or the complete new one, with matching BM25 statistics.
    vectors = []
    for start in range(0, len(rows), 64):
        batch = await asyncio.to_thread(models.embed, [r['content'] for r in rows[start:start + 64]])
        if len(batch) != len(rows[start:start + 64]):
            raise ValueError('Embedding model returned the wrong number of vectors.')
        vectors.extend(vector_literal(v, settings.embedding_dim) for v in batch)
    await ensure_schema(pool, settings)
    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute('SELECT pg_advisory_xact_lock(%s)', (INDEX_LOCK_ID,))
            await conn.execute('DELETE FROM knowledge_chunks')
            async with conn.cursor() as cur:
                await cur.executemany('''INSERT INTO knowledge_chunks
                    (id, doc_id, content, content_segmented, embedding, metadata, term_counts, token_count)
                    VALUES (%s, %s, %s, %s, %s::vector, %s, %s, %s)''', [
                        (r['id'], r['doc_id'], r['content'], r['content_segmented'], vector,
                         Jsonb(r['metadata']), Jsonb(r['term_counts']), r['token_count'])
                        for r, vector in zip(rows, vectors)
                    ])
            await conn.execute('DELETE FROM knowledge_term_stats')
            await conn.execute('''INSERT INTO knowledge_term_stats (term, document_frequency)
                SELECT term, count(*) FROM knowledge_chunks,
                LATERAL jsonb_object_keys(term_counts) AS terms(term) GROUP BY term''')
            await conn.execute('''INSERT INTO knowledge_index
                (singleton, embedding_model, embedding_dim, document_count, total_length)
                VALUES (TRUE, %s, %s, %s, %s) ON CONFLICT (singleton) DO UPDATE SET
                embedding_model = EXCLUDED.embedding_model, embedding_dim = EXCLUDED.embedding_dim,
                document_count = EXCLUDED.document_count, total_length = EXCLUDED.total_length, updated_at = now()''',
                (settings.embedding_model, settings.embedding_dim, len(rows), sum(r['token_count'] for r in rows)))
        await conn.execute('ANALYZE knowledge_chunks')
    return len(rows)


async def main(args):
    settings = BackendSettings()
    if not settings.db_uri:
        raise ValueError('Set DB_URI to your pgvector PostgreSQL database before ingestion.')
    documents = json.loads(args.documents.read_text(encoding='utf-8')) if args.documents else None
    if documents is not None and not isinstance(documents, list):
        raise ValueError('--documents must contain a JSON array of id/title/text objects.')
    async with open_checkpointer(settings) as (_, pool):
        n = await build_index(pool, RAGSettings(), documents)
    print(f'PostgreSQL knowledge index rebuilt atomically: {n} chunks.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--documents', type=Path, help='JSON corpus; replaces the complete PostgreSQL knowledge index.')
    with asyncio.Runner(loop_factory=selector_loop_factory) as runner:
        runner.run(main(parser.parse_args()))
