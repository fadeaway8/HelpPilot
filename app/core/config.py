"""Environment-backed settings for the HTTP service."""
from dataclasses import dataclass, field
import math
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def env_bool(name: str, default: str = 'false') -> bool:
    value = os.getenv(name, default).strip().lower()
    if value not in ('true', 'false', '1', '0'):
        raise ValueError(f'{name} must be true, false, 1 or 0.')
    return value in ('true', '1')


@dataclass(frozen=True)
class BackendSettings:
    mock_llm: bool = field(default_factory=lambda: env_bool('MOCK_LLM'))
    mock_ttft_ms: float = field(default_factory=lambda: float(os.getenv('MOCK_LLM_TTFT_MS', '150')))
    mock_token_interval_ms: float = field(default_factory=lambda: float(os.getenv('MOCK_LLM_TOKEN_INTERVAL_MS', '30')))
    health_timeout: float = field(default_factory=lambda: float(os.getenv('HEALTH_CHECK_TIMEOUT', '2')))
    db_uri: str = field(default_factory=lambda: os.getenv("DB_URI", "").strip())
    redis_url: str = field(default_factory=lambda: os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0").strip())
    pool_max_size: int = field(default_factory=lambda: int(os.getenv("DB_POOL_MAX_SIZE", "20")))
    pool_timeout: float = field(default_factory=lambda: float(os.getenv("DB_POOL_TIMEOUT", "30")))
    shutdown_timeout: float = field(default_factory=lambda: float(os.getenv("STREAM_SHUTDOWN_TIMEOUT", "30")))
    refund_sweep_interval: float = field(default_factory=lambda: float(os.getenv('REFUND_SWEEP_INTERVAL', '30')))
    refund_recovery_delay: float = field(default_factory=lambda: float(os.getenv('REFUND_RECOVERY_DELAY', '120')))
    refund_retry_delay: float = field(default_factory=lambda: float(os.getenv('REFUND_RETRY_DELAY', '30')))
    refund_attempt_timeout: float = field(default_factory=lambda: float(os.getenv('REFUND_ATTEMPT_TIMEOUT', '60')))
    refund_lease_seconds: float = field(default_factory=lambda: float(os.getenv('REFUND_LEASE_SECONDS', '120')))
    refund_max_retries: int = field(default_factory=lambda: int(os.getenv('REFUND_MAX_RETRIES', '3')))
    refund_worker_concurrency: int = field(default_factory=lambda: int(os.getenv('REFUND_WORKER_CONCURRENCY', '4')))
    refund_sweep_batch_size: int = field(default_factory=lambda: int(os.getenv('REFUND_SWEEP_BATCH_SIZE', '20')))

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in (self.mock_ttft_ms, self.mock_token_interval_ms)):
            raise ValueError('Mock delays must be finite and nonnegative.')
        if not math.isfinite(self.health_timeout) or self.health_timeout <= 0:
            raise ValueError('HEALTH_CHECK_TIMEOUT must be finite and positive.')
        if self.db_uri and not self.db_uri.startswith(("postgresql://", "postgres://")):
            raise ValueError("DB_URI must use postgresql:// or postgres://.")
        if not self.redis_url.startswith(('redis://', 'rediss://')):
            raise ValueError('REDIS_URL must use redis:// or rediss://.')
        if self.db_uri and self.pool_max_size < 2:
            raise ValueError('PostgreSQL requires at least two pooled connections for graph operations.')
        if self.pool_max_size < 1 or self.pool_timeout <= 0 or self.shutdown_timeout <= 0:
            raise ValueError("Database pool size and timeout must be positive.")
        durations = (self.refund_sweep_interval, self.refund_retry_delay, self.refund_attempt_timeout, self.refund_lease_seconds)
        if (any(not math.isfinite(value) or value <= 0 for value in durations)
                or not math.isfinite(self.refund_recovery_delay) or self.refund_recovery_delay < 0
                or min(self.refund_max_retries, self.refund_worker_concurrency, self.refund_sweep_batch_size) < 1):
            raise ValueError('Refund intervals, timeouts and worker limits must be positive (recovery delay may be zero).')
        if self.refund_lease_seconds <= self.refund_attempt_timeout:
            raise ValueError('REFUND_LEASE_SECONDS must exceed REFUND_ATTEMPT_TIMEOUT.')

    @property
    def checkpoint_backend(self) -> str:
        return "postgres" if self.db_uri else "sqlite"
