"""A bounded Redis lease; database guards remain authoritative after expiry."""
import uuid

from redis.asyncio import Redis


RELEASE_LOCK_LUA = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
end
return 0
"""

RENEW_LOCK_LUA = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('expire', KEYS[1], tonumber(ARGV[2]))
end
return 0
"""


class AsyncRedisLock:
    def __init__(self, redis_client: Redis, key: str, expire_seconds: int = 15):
        if expire_seconds <= 0:
            raise ValueError("Lock expiry must be positive.")
        self.redis = redis_client
        self.key = key
        self.expire_seconds = expire_seconds
        self.token = uuid.uuid4().hex

    async def acquire(self) -> bool:
        return bool(await self.redis.set(self.key, self.token, nx=True, ex=self.expire_seconds))

    async def renew(self) -> bool:
        return bool(await self.redis.eval(RENEW_LOCK_LUA, 1, self.key, self.token, str(self.expire_seconds)))

    async def release(self) -> None:
        await self.redis.eval(RELEASE_LOCK_LUA, 1, self.key, self.token)
