"""Idempotent schema setup. Incompatible embeddings require an explicit rebuild."""
from psycopg import sql

SCHEMA_LOCK_ID = 7284012301
INDEX_LOCK_ID = 7284012302


async def ensure_schema(pool, settings):
    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute('SELECT pg_advisory_xact_lock(%s)', (SCHEMA_LOCK_ID,))
            await conn.execute('CREATE EXTENSION IF NOT EXISTS vector')
            await conn.execute(sql.SQL('''
                CREATE TABLE IF NOT EXISTS knowledge_chunks (
                    id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    content_segmented TEXT NOT NULL,
                    tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple'::regconfig, content_segmented)) STORED,
                    embedding vector({dimension}) NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}',
                    term_counts JSONB NOT NULL,
                    token_count INTEGER NOT NULL CHECK (token_count > 0)
                )
            ''').format(dimension=sql.Literal(settings.embedding_dim)))
            # Inspect the actual type as well as the manifest: never mix models,
            # silently truncate vectors, or drop a pre-existing index on startup.
            cur = await conn.execute('''
                SELECT format_type(atttypid, atttypmod) AS type
                FROM pg_attribute WHERE attrelid = 'knowledge_chunks'::regclass
                AND attname = 'embedding' AND NOT attisdropped
            ''')
            row = await cur.fetchone()
            if row['type'] != f'vector({settings.embedding_dim})':
                raise ValueError('Existing knowledge_chunks dimension differs from RAG_EMBEDDING_DIM. Migrate/rebuild explicitly.')
            await conn.execute('''CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
                ON knowledge_chunks USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64)''')
            await conn.execute('CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin ON knowledge_chunks USING gin(tsv)')
            await conn.execute('''CREATE TABLE IF NOT EXISTS knowledge_index (
                singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
                embedding_model TEXT NOT NULL, embedding_dim INTEGER NOT NULL,
                document_count BIGINT NOT NULL, total_length BIGINT NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )''')
            await conn.execute('''CREATE TABLE IF NOT EXISTS knowledge_term_stats (
                term TEXT PRIMARY KEY, document_frequency BIGINT NOT NULL
            )''')


async def validate_index(pool, settings, *, allow_empty=False):
    async with pool.connection() as conn:
        cur = await conn.execute('SELECT * FROM knowledge_index WHERE singleton')
        manifest = await cur.fetchone()
    if manifest is None or manifest['document_count'] == 0:
        if allow_empty:
            return
        raise RuntimeError('Knowledge index is empty. Run: python -m app.rag.ingest')
    if (manifest['embedding_model'], manifest['embedding_dim']) != (settings.embedding_model, settings.embedding_dim):
        raise ValueError('Knowledge index uses a different embedding model/dimension. Rebuild explicitly with app.rag.ingest.')
