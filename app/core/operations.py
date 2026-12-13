"""Serialize graph writers without pinning DB pool slots during slow SSE streams."""
from contextlib import AsyncExitStack, asynccontextmanager
import asyncio
import hashlib
import logging

from fastapi import HTTPException
from redis.exceptions import RedisError

from .redis_lock import AsyncRedisLock

logger = logging.getLogger(__name__)


class ThreadLease:
    def __init__(self, local, stack, redis_lock, renew_task=None):
        self.local = local
        self.stack = stack
        self.redis_lock = redis_lock
        self.renew_task = renew_task

    async def release(self):
        try:
            if self.renew_task is not None:
                self.renew_task.cancel()
                await asyncio.gather(self.renew_task, return_exceptions=True)
            await self.stack.aclose()
        finally:
            try:
                if self.redis_lock is not None:
                    await self.redis_lock.release()
            except RedisError:
                # The TTL cleans up the lease. Do not mask a committed decision.
                logger.warning('Redis lease release failed; waiting for TTL expiry.')
            finally:
                self.local.release()


async def _keepalive_redis_lock(redis_lock: AsyncRedisLock, interval: float):
    while True:
        await asyncio.sleep(interval)
        try:
            if not await redis_lock.renew():
                break
        except (RedisError, AttributeError):
            logger.warning('Redis lease renewal failed for key %s.', redis_lock.key)
            break


async def acquire_thread(request, thread_id, *, use_redis=True, hold_db_lock=False):
    locks = request.app.state.thread_locks
    local = locks.get(thread_id)
    if local is None:
        local = asyncio.Lock()
        locks[thread_id] = local
    if local.locked():
        raise HTTPException(409, 'This conversation already has an active run.')
    await local.acquire()
    stack = AsyncExitStack()
    redis_lock = None
    renew_task = None
    try:
        if request.app.state.refunds is not None:
            if use_redis:
                digest = hashlib.sha256(thread_id.encode()).hexdigest()
                redis_lock = AsyncRedisLock(request.app.state.redis, f'lock:thread:{digest}', expire_seconds=30)
                if not await redis_lock.acquire():
                    redis_lock = None  # We never owned this lease.
                    raise HTTPException(409, 'This conversation already has an active run.')
                renew_task = asyncio.create_task(_keepalive_redis_lock(redis_lock, 10.0))
            if hold_db_lock:
                slots = getattr(request.app.state, 'writer_slots', None)
                if slots is not None:
                    try:
                        await asyncio.wait_for(slots.acquire(), timeout=request.app.state.settings.pool_timeout)
                    except TimeoutError:
                        raise HTTPException(503, 'Graph worker capacity exhausted. Retry later.') from None
                    stack.callback(slots.release)
                conn = await stack.enter_async_context(request.app.state.pool.connection())
                await stack.enter_async_context(conn.transaction())
                # The transaction-level guard outlives job lease expiry and is
                # released by PostgreSQL on process/connection death.
                cur = await conn.execute('SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0)) AS locked', (thread_id,))
                if not (await cur.fetchone())['locked']:
                    raise HTTPException(409, 'This conversation is still running in another worker.')
        return ThreadLease(local, stack, redis_lock, renew_task=renew_task)
    except BaseException:
        await ThreadLease(local, stack, redis_lock, renew_task=renew_task).release()
        raise


@asynccontextmanager
async def thread_operation(request, thread_id, *, use_redis=True, hold_db_lock=False):
    lease = await acquire_thread(request, thread_id, use_redis=use_redis, hold_db_lock=hold_db_lock)
    try:
        yield
    finally:
        await lease.release()
