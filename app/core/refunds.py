"""PostgreSQL is the authority for decisions and simulated money movement."""
import hashlib
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from .payment_gateway import SimulatedPaymentGateway


class RefundProblem(Exception):
    def __init__(self, detail: str, status_code: int = 409):
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def request_hash(thread_id: str, action: str, approver_id: str, reason: str) -> str:
    body = json.dumps([thread_id, action, approver_id, reason], ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(body.encode()).hexdigest()


def money(value) -> Decimal:
    try:
        amount = Decimal(str(value))
        if not amount.is_finite() or amount <= 0 or amount >= Decimal('100000000'):
            raise ValueError
        if amount != amount.quantize(Decimal('0.01')):
            raise ValueError
        return amount
    except (InvalidOperation, ValueError):
        raise RefundProblem('Invalid refund amount.', 422) from None


class RefundStore:
    def __init__(self, pool, gateway=None):
        self.pool = pool
        self.gateway = gateway or SimulatedPaymentGateway(pool)

    async def setup(self):
        async with self.pool.connection() as conn:
            async with conn.transaction():
                # Serialize concurrent worker startup/migrations.
                await conn.execute("SELECT pg_advisory_xact_lock(7284012102)")
                await conn.execute('CREATE TABLE IF NOT EXISTS refund_schema_migrations (v INT PRIMARY KEY)')
                cur = await conn.execute('SELECT 1 FROM refund_schema_migrations WHERE v = 3')
                if await cur.fetchone():
                    return
                await conn.execute(Path(__file__).with_name('refund_schema.sql').read_text(encoding='utf-8'), prepare=False)
                await conn.execute('INSERT INTO refund_schema_migrations (v) VALUES (3) ON CONFLICT (v) DO NOTHING')

    async def get_ticket(self, thread_id):
        async with self.pool.connection() as conn:
            cur = await conn.execute('SELECT * FROM refund_tickets WHERE thread_id = %s', (thread_id,))
            return await cur.fetchone()

    async def get_request(self, key):
        async with self.pool.connection() as conn:
            cur = await conn.execute('SELECT * FROM refund_requests WHERE idempotency_key = %s', (key,))
            return await cur.fetchone()

    async def has_unfinished(self, thread_id):
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT 1 FROM refund_requests WHERE thread_id = %s AND state IN ('PROCESSING','FAILED')", (thread_id,)
            )
            return await cur.fetchone() is not None

    async def ensure_ticket(self, thread_id, order_id, amount):
        amount = money(amount)
        if not thread_id or len(thread_id) > 64 or not order_id or len(order_id) > 64:
            raise RefundProblem('Refund thread/order IDs must contain 1-64 characters.', 422)
        async with self.pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(
                    'INSERT INTO refund_tickets (thread_id, order_id, amount) VALUES (%s, %s, %s) '
                    'ON CONFLICT DO NOTHING', (thread_id, order_id, amount),
                )
                cur = await conn.execute('SELECT * FROM refund_tickets WHERE thread_id = %s', (thread_id,))
                ticket = await cur.fetchone()
                if ticket is None or ticket['order_id'] != order_id or ticket['amount'] != amount:
                    raise RefundProblem('This order or conversation already has a different refund ticket.')
                return ticket

    async def bind_approval(self, thread_id, approval_id):
        async with self.pool.connection() as conn:
            await conn.execute(
                'UPDATE refund_tickets SET approval_id = %s WHERE thread_id = %s AND approval_id IS NULL',
                (approval_id, thread_id),
            )

    async def decide(self, ticket, key, fingerprint, action, approver_id, reason, recovery_delay=120):
        try:
            async with self.pool.connection() as conn:
                async with conn.transaction():
                    await conn.execute(
                        'INSERT INTO refund_requests (idempotency_key, thread_id, request_hash, action, approver_id, reason) '
                        'VALUES (%s, %s, %s, %s, %s, %s)',
                        (key, ticket['thread_id'], fingerprint, action, approver_id, reason),
                    )
                    cur = await conn.execute(
                        "UPDATE refund_tickets SET status = 'PROCESSING', action = %s, version = version + 1, idempotency_key = %s, "
                        "approver_id = %s, reason = %s, updated_at = NOW(), "
                        "next_attempt_at = NOW() + (%s * INTERVAL '1 second') "
                        "WHERE thread_id = %s AND status = 'PENDING' AND version = %s RETURNING id",
                        (action, key, approver_id, reason, recovery_delay,
                         ticket['thread_id'], ticket['version']),
                    )
                    if await cur.fetchone() is None:
                        raise RefundProblem('Concurrent decision or ticket already decided.')
        except UniqueViolation:
            raise RefundProblem('Idempotency key or refund ticket already used.') from None

    async def execute_refund(self, thread_id):
        async with self.pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute('SELECT * FROM refund_tickets WHERE thread_id = %s FOR UPDATE', (thread_id,))
                ticket = await cur.fetchone()
                if ticket is None or ticket['status'] not in ('PROCESSING', 'COMPLETED') or ticket['action'] != 'approve':
                    raise RefundProblem('A durable approval is required before refund execution.')
                cur = await conn.execute('SELECT result FROM refund_executions WHERE order_id = %s', (ticket['order_id'],))
                existing = await cur.fetchone()
                if existing:
                    return existing['result'], False
                if ticket['status'] != 'PROCESSING':
                    raise RefundProblem('Completed ticket has no refund receipt; reconcile it first.')
        # Execute external payment call outside the local DB row lock. Reconciles
        # transparently on retry via the stable order-based idempotency key.
        gateway_key = f"refund-pay-{ticket['order_id']}"
        result = await self.gateway.submit_refund(
            idempotency_key=gateway_key,
            order_id=ticket['order_id'],
            thread_id=thread_id,
            amount=ticket['amount'],
        )
        async with self.pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute('SELECT result FROM refund_executions WHERE order_id = %s', (ticket['order_id'],))
                existing = await cur.fetchone()
                if existing:
                    return existing['result'], False
                cur = await conn.execute(
                    'INSERT INTO refund_executions (order_id, thread_id, amount, result) VALUES (%s, %s, %s, %s) '
                    'ON CONFLICT (order_id) DO NOTHING RETURNING order_id',
                    (ticket['order_id'], thread_id, ticket['amount'], Jsonb(result)),
                )
                created = (await cur.fetchone()) is not None
                return result, created

    async def claim(self, thread_id, token, lease_seconds, *, fast=False):
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE refund_tickets t SET lease_owner = %s, lease_until = NOW() + (%s * INTERVAL '1 second'), "
                "updated_at = NOW() WHERE thread_id = %s AND status = 'PROCESSING' "
                "AND (lease_until IS NULL OR lease_until <= NOW()) "
                "AND (next_attempt_at <= NOW() OR (%s AND retry_count = 0)) "
                "AND EXISTS (SELECT 1 FROM refund_requests r WHERE r.idempotency_key = t.idempotency_key "
                "AND r.thread_id = t.thread_id AND r.state = 'PROCESSING') RETURNING t.*",
                (token, lease_seconds, thread_id, fast),
            )
            return await cur.fetchone()

    async def find_due(self, limit):
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT thread_id FROM refund_tickets WHERE status = 'PROCESSING' AND next_attempt_at <= NOW() "
                "AND (lease_until IS NULL OR lease_until <= NOW()) ORDER BY next_attempt_at, updated_at LIMIT %s", (limit,),
            )
            return [row['thread_id'] for row in await cur.fetchall()]

    async def release_claim(self, thread_id, token):
        async with self.pool.connection() as conn:
            await conn.execute(
                "UPDATE refund_tickets SET lease_owner = NULL, lease_until = NULL, next_attempt_at = NOW() "
                "WHERE thread_id = %s AND status = 'PROCESSING' AND lease_owner = %s", (thread_id, token),
            )

    async def fail_attempt(self, thread_id, token, error_code, max_retries, retry_delay):
        async with self.pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    "UPDATE refund_tickets SET retry_count = retry_count + 1, last_error = %s, "
                    "status = CASE WHEN retry_count + 1 >= %s THEN 'FAILED' ELSE 'PROCESSING' END, "
                    "version = version + CASE WHEN retry_count + 1 >= %s THEN 1 ELSE 0 END, "
                    "lease_owner = NULL, lease_until = NULL, updated_at = NOW(), "
                    "next_attempt_at = NOW() + (%s * POWER(2, LEAST(retry_count, 6)) * INTERVAL '1 second') "
                    "WHERE thread_id = %s AND status = 'PROCESSING' AND lease_owner = %s RETURNING *",
                    (error_code, max_retries, max_retries, retry_delay, thread_id, token),
                )
                ticket = await cur.fetchone()
                if ticket and ticket['status'] == 'FAILED':
                    response = {'status': 'FAILED', 'thread_id': thread_id, 'final_reply': None,
                                'message': 'Automatic recovery exhausted; manual review is required.'}
                    await conn.execute(
                        "UPDATE refund_requests SET state = 'FAILED', response = %s, updated_at = NOW() "
                        "WHERE idempotency_key = %s AND state = 'PROCESSING'", (Jsonb(response), ticket['idempotency_key']),
                    )
                return ticket

    async def finish(self, key, response, token):
        async with self.pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    "SELECT * FROM refund_tickets WHERE idempotency_key = %s AND status = 'PROCESSING' "
                    "AND lease_owner = %s FOR UPDATE", (key, token),
                )
                ticket = await cur.fetchone()
                if ticket is None:
                    raise RefundProblem('Worker no longer owns the processing lease.')
                expected = 'COMPLETED' if ticket['action'] == 'approve' else 'REJECTED'
                if response['status'] != expected or response['thread_id'] != ticket['thread_id'] or not response['final_reply']:
                    raise RefundProblem('Invalid final refund outcome.')
                cur = await conn.execute('SELECT 1 FROM refund_executions WHERE thread_id = %s', (ticket['thread_id'],))
                paid = await cur.fetchone() is not None
                if paid != (ticket['action'] == 'approve'):
                    raise RefundProblem('Refund receipt does not match the accepted action.')
                await conn.execute(
                    'UPDATE refund_tickets SET status = %s, version = version + 1, lease_owner = NULL, lease_until = NULL, '
                    'last_error = NULL, updated_at = NOW() WHERE id = %s', (expected, ticket['id']),
                )
                cur = await conn.execute(
                    "UPDATE refund_requests SET state = 'DONE', response = %s, updated_at = NOW() "
                    "WHERE idempotency_key = %s AND state = 'PROCESSING' RETURNING thread_id", (Jsonb(response), key),
                )
                if await cur.fetchone() is None:
                    raise RefundProblem('The durable request is not processing.')
