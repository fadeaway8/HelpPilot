"""Opt-in cold-start migration concurrency tests in disposable schemas."""
import asyncio
import os
import unittest
from unittest.mock import patch
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import uuid

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from app.core.config import BackendSettings
from app.core.persistence import open_checkpointer


@unittest.skipUnless(os.getenv('TEST_POSTGRES_URI'), 'Set TEST_POSTGRES_URI for PostgreSQL bootstrap tests.')
class PostgresBootstrapTests(unittest.IsolatedAsyncioTestCase):
    def _setupAsyncioRunner(self):
        self._asyncioRunner = asyncio.Runner(debug=True, loop_factory=asyncio.SelectorEventLoop)

    async def asyncSetUp(self):
        uri = os.environ['TEST_POSTGRES_URI']
        self.admin = await psycopg.AsyncConnection.connect(uri, autocommit=True, row_factory=dict_row)
        self.addAsyncCleanup(self.admin.close)
        self.schema = 'checkpoint_bootstrap_' + uuid.uuid4().hex
        await self.admin.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(self.schema)))
        self.addAsyncCleanup(self.drop_schema)
        parts = urlsplit(uri)
        query = dict(parse_qsl(parts.query))
        query['options'] = '-csearch_path=' + self.schema
        scoped_uri = urlunsplit(parts._replace(query=urlencode(query)))
        self.settings = BackendSettings(db_uri=scoped_uri, pool_max_size=2, pool_timeout=15)

    async def drop_schema(self):
        # The name is generated here, never taken from an environment variable.
        await self.admin.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(self.schema)))

    async def test_concurrent_cold_start_serializes_migrations(self):
        original = AsyncPostgresSaver.setup
        active = 0
        peak = 0
        calls = 0

        async def slow_setup(saver):
            nonlocal active, peak, calls
            active += 1
            calls += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.05)
                await original(saver)
            finally:
                active -= 1

        async def start_worker():
            async with open_checkpointer(self.settings) as (saver, pool):
                async with pool.connection() as connection:
                    cursor = await connection.execute('SELECT COUNT(*) AS count FROM checkpoint_migrations')
                    self.assertEqual((await cursor.fetchone())['count'], len(saver.MIGRATIONS))
                self.assertIsNone(await saver.aget_tuple({'configurable': {'thread_id': 'new-thread'}}))
            self.assertTrue(pool.closed)

        with patch.object(AsyncPostgresSaver, 'setup', new=slow_setup):
            results = await asyncio.gather(*(start_worker() for _ in range(4)), return_exceptions=True)
        errors = [str(result) for result in results if isinstance(result, BaseException)]
        self.assertEqual(errors, [], errors)
        self.assertEqual(calls, 4)
        self.assertEqual(peak, 1, 'Independent workers must not run checkpoint migrations concurrently.')

    async def test_failed_setup_releases_guard_and_allows_retry(self):
        with patch.object(AsyncPostgresSaver, 'setup', side_effect=RuntimeError('injected startup failure')):
            with self.assertRaisesRegex(RuntimeError, 'injected startup failure'):
                async with open_checkpointer(self.settings):
                    self.fail('A failed setup must not yield a checkpointer.')
        # A different connection must be able to acquire the migration guard.
        # Use the public constant so this also detects pooled session lock leaks.
        from app.core.persistence import CHECKPOINT_SETUP_LOCK_ID
        cursor = await self.admin.execute(
            'SELECT pg_try_advisory_lock(%s) AS acquired', (CHECKPOINT_SETUP_LOCK_ID,),
        )
        acquired = (await cursor.fetchone())['acquired']
        try:
            self.assertTrue(acquired)
        finally:
            if acquired:
                await self.admin.execute('SELECT pg_advisory_unlock(%s)', (CHECKPOINT_SETUP_LOCK_ID,))
        async with open_checkpointer(self.settings) as (saver, pool):
            self.assertIsNone(await saver.aget_tuple({'configurable': {'thread_id': 'retry-after-failure'}}))
