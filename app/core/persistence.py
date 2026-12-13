"""Own asynchronous checkpoint connections for one application lifespan."""
import asyncio
from contextlib import asynccontextmanager
import sys

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from helppilot import config
from .config import BackendSettings


CHECKPOINT_SETUP_LOCK_ID = 7284012101


async def setup_postgres_checkpointer(pool, lock_timeout=30):
    """Serialize cold-start migrations across processes on the target database."""
    async with pool.connection() as connection:
        try:
            async with asyncio.timeout(lock_timeout):
                while True:
                    cursor = await connection.execute(
                        'SELECT pg_try_advisory_lock(%s) AS acquired', (CHECKPOINT_SETUP_LOCK_ID,),
                    )
                    if (await cursor.fetchone())['acquired']:
                        break
                    # A blocking pg_advisory_lock SELECT retains a snapshot and
                    # can deadlock the owner's CREATE INDEX CONCURRENTLY, which
                    # waits for older snapshots. End each attempt in autocommit.
                    await asyncio.sleep(0.1)
            try:
                # The migration includes CREATE INDEX CONCURRENTLY, so it must
                # stay in autocommit. Use the same session that owns the guard;
                # a transaction around setup() would break those migrations.
                await AsyncPostgresSaver(connection).setup()
            finally:
                await connection.execute('SELECT pg_advisory_unlock(%s)', (CHECKPOINT_SETUP_LOCK_ID,))
        except BaseException:
            # Never return a potentially locked session to the pool if acquiring
            # or releasing the guard fails (including cancellation/network loss).
            await connection.close()
            raise


@asynccontextmanager
async def open_checkpointer(settings: BackendSettings):
    if not settings.db_uri:
        async with AsyncSqliteSaver.from_conn_string(str(config.CHECKPOINT_DB_PATH)) as checkpointer:
            await checkpointer.setup()
            yield checkpointer, None
        return

    if sys.platform == "win32" and isinstance(asyncio.get_running_loop(), asyncio.ProactorEventLoop):
        raise RuntimeError(
            "Psycopg requires a selector event loop on Windows. "
            "Start with --loop app.core.persistence:selector_loop_factory."
        )
    async with AsyncConnectionPool(
        conninfo=settings.db_uri,
        min_size=1,
        max_size=settings.pool_max_size,
        timeout=settings.pool_timeout,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=False,
    ) as pool:
        await pool.wait(timeout=settings.pool_timeout)
        await setup_postgres_checkpointer(pool, lock_timeout=settings.pool_timeout)
        checkpointer = AsyncPostgresSaver(pool)
        yield checkpointer, pool


def selector_loop_factory():
    """Uvicorn loop factory for psycopg on Windows."""
    return asyncio.SelectorEventLoop()
