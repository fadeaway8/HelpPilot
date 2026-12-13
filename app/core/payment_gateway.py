"""Simulated external payment gateway with idempotency keys, fault injection, and reconciliation."""
from __future__ import annotations

import asyncio
from decimal import Decimal
import os
from typing import Any

from psycopg.types.json import Jsonb


class PaymentAmbiguousError(RuntimeError):
    """Raised when the gateway outcome is unknown (e.g. post-commit network timeout)."""


class PaymentTransientError(RuntimeError):
    """Raised on retryable gateway errors (e.g. HTTP 502/503 before execution)."""


class SimulatedPaymentGateway:
    """PostgreSQL-backed external payment simulator supporting deterministic reconciliation."""

    def __init__(self, pool, *, fault_mode: str | None = None, delay_ms: float | None = None):
        self.pool = pool
        self.fault_mode = fault_mode if fault_mode is not None else os.getenv('PAYMENT_FAULT_MODE', 'none').strip().lower()
        self.delay_ms = delay_ms if delay_ms is not None else float(os.getenv('PAYMENT_GATEWAY_DELAY_MS', '0'))
        self._injected_keys: set[str] = set()

    async def query_refund(self, idempotency_key: str) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                'SELECT result FROM payment_gateway_txns WHERE idempotency_key = %s',
                (idempotency_key,),
            )
            row = await cur.fetchone()
            return row['result'] if row else None

    async def submit_refund(self, *, idempotency_key: str, order_id: str, thread_id: str, amount: Decimal) -> dict[str, Any]:
        if self.delay_ms > 0:
            await asyncio.sleep(self.delay_ms / 1000.0)

        # Always reconcile first: a real gateway honoring idempotency keys returns
        # the original transaction if it already committed.
        existing = await self.query_refund(idempotency_key)
        if existing is not None:
            return existing

        if self.fault_mode == 'transient_502' and idempotency_key not in self._injected_keys:
            self._injected_keys.add(idempotency_key)
            raise PaymentTransientError('Payment gateway returned HTTP 502 Bad Gateway.')

        result = {
            'refund_id': f'RF-{order_id}',
            'gateway_txn_id': f'GW-{order_id}',
            'order_id': order_id,
            'amount': float(amount),
            'status': 'refunded',
            'idempotency_key': idempotency_key,
        }
        async with self.pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(
                    'INSERT INTO payment_gateway_txns (idempotency_key, order_id, thread_id, amount, status, result) '
                    'VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (idempotency_key) DO NOTHING',
                    (idempotency_key, order_id, thread_id, amount, 'SUCCEEDED', Jsonb(result)),
                )
        if self.fault_mode == 'timeout_after_commit' and idempotency_key not in self._injected_keys:
            self._injected_keys.add(idempotency_key)
            raise PaymentAmbiguousError('Gateway response timed out after payout commit; reconciliation required.')
        return result
