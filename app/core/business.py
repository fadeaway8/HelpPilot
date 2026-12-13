"""Async PostgreSQL business store unifying customers, orders, approvals, memory, and audit logs."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from psycopg.types.json import Jsonb

BUSINESS_SCHEMA_LOCK_ID = 7284012201


class BusinessStore:
    def __init__(self, pool):
        self.pool = pool

    async def setup(self) -> None:
        async with self.pool.connection() as conn:
            async with conn.transaction():
                await conn.execute('SELECT pg_advisory_xact_lock(%s)', (BUSINESS_SCHEMA_LOCK_ID,))
                await conn.execute('CREATE TABLE IF NOT EXISTS business_schema_migrations (v INT PRIMARY KEY)')
                cur = await conn.execute('SELECT 1 FROM business_schema_migrations WHERE v = 1')
                if await cur.fetchone():
                    return
                schema_sql = Path(__file__).with_name('business_schema.sql').read_text(encoding='utf-8')
                await conn.execute(schema_sql, prepare=False)
                await conn.execute('INSERT INTO business_schema_migrations (v) VALUES (1)')

    async def is_empty(self) -> bool:
        async with self.pool.connection() as conn:
            cur = await conn.execute('SELECT 1 FROM customers LIMIT 1')
            return (await cur.fetchone()) is None

    async def seed_defaults(self, *, reset: bool = False) -> None:
        from helppilot.seed import CUSTOMERS, ORDERS, STORED_FACTS, TICKETS

        async with self.pool.connection() as conn:
            async with conn.transaction():
                if reset:
                    for table in ('stored_facts', 'tickets', 'orders', 'customers'):
                        await conn.execute(f'DELETE FROM {table}')
                async with conn.cursor() as cur:
                    await cur.executemany(
                        'INSERT INTO customers (id, name, email) VALUES (%s, %s, %s) ON CONFLICT (id) DO NOTHING',
                        CUSTOMERS,
                    )
                    await cur.executemany(
                        'INSERT INTO tickets (id, customer_id, subject, status) VALUES (%s, %s, %s, %s) '
                        'ON CONFLICT (id) DO NOTHING',
                        TICKETS,
                    )
                    await cur.executemany(
                        'INSERT INTO orders (id, customer_id, item, amount, status, carrier, tracking_number, last_scan) '
                        'VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING',
                        ORDERS,
                    )
                    facts = [
                        (cid, fact, 'seed')
                        for cid, fact_list in STORED_FACTS.items()
                        for fact in fact_list
                    ]
                    await cur.executemany(
                        'INSERT INTO stored_facts (customer_id, fact, source) VALUES (%s, %s, %s) '
                        'ON CONFLICT (customer_id, fact) DO NOTHING',
                        facts,
                    )

    async def health_check(self) -> None:
        async with self.pool.connection() as conn:
            await conn.execute('SELECT 1 FROM customers LIMIT 1')

    async def list_customers(self) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            cur = await conn.execute('SELECT id, name FROM customers ORDER BY id')
            return [dict(row) for row in await cur.fetchall()]

    async def get_customer(self, customer_id: str) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute('SELECT * FROM customers WHERE id = %s', (customer_id,))
            row = await cur.fetchone()
            return dict(row) if row else None

    async def create_thread(self, thread_id: str, customer_id: str, checkpoint_backend: str = 'postgres') -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                'INSERT INTO threads (id, customer_id, checkpoint_backend) VALUES (%s, %s, %s) '
                'ON CONFLICT (id) DO NOTHING',
                (thread_id, customer_id, checkpoint_backend),
            )

    async def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute('SELECT * FROM threads WHERE id = %s', (thread_id,))
            row = await cur.fetchone()
            if row is None:
                return None
            out = dict(row)
            if out.get('created_at') is not None:
                out['created_at'] = out['created_at'].isoformat()
            return out

    async def get_stored_facts(self, customer_id: str) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                'SELECT id, fact, source, created_at FROM stored_facts WHERE customer_id = %s ORDER BY id',
                (customer_id,),
            )
            rows = await cur.fetchall()
            out = []
            for row in rows:
                d = dict(row)
                if d.get('created_at') is not None:
                    d['created_at'] = d['created_at'].isoformat()
                out.append(d)
            return out

    async def add_stored_facts(self, customer_id: str, facts: list[str], source: str = 'conversation') -> int:
        cleaned = [f.strip() for f in facts if isinstance(f, str) and f.strip()]
        if not cleaned or not customer_id:
            return 0
        async with self.pool.connection() as conn:
            cur = await conn.execute('SELECT 1 FROM customers WHERE id = %s', (customer_id,))
            if await cur.fetchone() is None:
                return 0
            inserted = 0
            for fact in cleaned:
                cur = await conn.execute(
                    'INSERT INTO stored_facts (customer_id, fact, source) VALUES (%s, %s, %s) '
                    'ON CONFLICT (customer_id, fact) DO NOTHING RETURNING id',
                    (customer_id, fact[:240], source),
                )
                if await cur.fetchone() is not None:
                    inserted += 1
            return inserted

    async def get_customer_context(self, customer_id: str | None) -> str:
        if not customer_id:
            return '(no customer identified)'
        async with self.pool.connection() as conn:
            cur = await conn.execute('SELECT * FROM customers WHERE id = %s', (customer_id,))
            cust = await cur.fetchone()
            if not cust:
                return f'(unknown customer {customer_id})'
            cur = await conn.execute(
                'SELECT fact FROM stored_facts WHERE customer_id = %s ORDER BY id DESC LIMIT 20',
                (customer_id,),
            )
            facts = [r['fact'] for r in await cur.fetchall()]
            cur = await conn.execute(
                'SELECT id, item, amount, status FROM orders WHERE customer_id = %s ORDER BY created_at DESC',
                (customer_id,),
            )
            orders = await cur.fetchall()
        lines = [f"Customer: {cust['name']} ({cust['id']}), email {cust['email']}"]
        if facts:
            lines.append('Known facts: ' + '; '.join(facts))
        if orders:
            lines.append('Orders: ' + '; '.join(
                f"{o['id']} — {o['item']} ${float(o['amount']):.2f} [{o['status']}]" for o in orders
            ))
        return '\n'.join(lines)

    async def get_order(self, order_id: str) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute('SELECT * FROM orders WHERE id = %s', (order_id,))
            row = await cur.fetchone()
            if not row:
                return None
            out = dict(row)
            out['amount'] = float(out['amount'])
            if out.get('created_at') is not None:
                out['created_at'] = out['created_at'].isoformat()
            return out

    async def log_action(
        self,
        action: str,
        payload: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        thread_id: str | None = None,
        customer_id: str | None = None,
    ) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                'INSERT INTO actions_log (thread_id, customer_id, action, payload, result) '
                'VALUES (%s, %s, %s, %s, %s)',
                (
                    thread_id,
                    customer_id,
                    action,
                    Jsonb(payload) if payload is not None else None,
                    Jsonb(result) if result is not None else None,
                ),
            )

    async def record_approval(self, thread_id: str, action: str, payload: dict[str, Any]) -> int:
        async with self.pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    "SELECT id FROM approvals WHERE thread_id = %s AND action = %s AND status = 'pending' "
                    'ORDER BY id DESC LIMIT 1',
                    (thread_id, action),
                )
                existing = await cur.fetchone()
                if existing:
                    return int(existing['id'])
                cur = await conn.execute(
                    "INSERT INTO approvals (thread_id, action, payload, status) VALUES (%s, %s, %s, 'pending') "
                    'RETURNING id',
                    (thread_id, action, Jsonb(payload)),
                )
                return int((await cur.fetchone())['id'])

    async def get_pending_approvals(self, checkpoint_backend: str | None = None) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            query = (
                "SELECT a.id, a.thread_id, a.action, a.payload, a.created_at FROM approvals a "
                "LEFT JOIN threads t ON t.id = a.thread_id WHERE a.status = 'pending'"
            )
            params: list[Any] = []
            if checkpoint_backend is not None:
                query += " AND COALESCE(t.checkpoint_backend, 'postgres') = %s"
                params.append(checkpoint_backend)
            cur = await conn.execute(query + ' ORDER BY a.id', params)
            rows = await cur.fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d['payload'] = d['payload'] or {}
            if d.get('created_at') is not None:
                d['created_at'] = d['created_at'].isoformat()
            out.append(d)
        return out

    async def get_approval(self, approval_id: int) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute('SELECT * FROM approvals WHERE id = %s', (approval_id,))
            row = await cur.fetchone()
            if not row:
                return None
            d = dict(row)
            d['payload'] = d['payload'] or {}
            if d.get('created_at') is not None:
                d['created_at'] = d['created_at'].isoformat()
            if d.get('decided_at') is not None:
                d['decided_at'] = d['decided_at'].isoformat()
            return d

    async def decide_approval(self, approval_id: int, approved: bool, decided_by: str = 'human') -> None:
        status = 'approved' if approved else 'rejected'
        async with self.pool.connection() as conn:
            await conn.execute(
                'UPDATE approvals SET status = %s, decided_by = %s, decided_at = NOW() WHERE id = %s',
                (status, decided_by, approval_id),
            )

    async def create_escalation_ticket(self, ticket_id: str, customer_id: str | None, subject: str) -> None:
        if not customer_id:
            return
        async with self.pool.connection() as conn:
            await conn.execute(
                "INSERT INTO tickets (id, customer_id, subject, status) VALUES (%s, %s, %s, 'escalated') "
                'ON CONFLICT (id) DO NOTHING',
                (ticket_id, customer_id, subject[:80]),
            )

    async def save_response(
        self,
        thread_id: str,
        reply: str,
        citations: list[str],
        customer_id: str | None = None,
        ticket_id: str | None = None,
    ) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                'INSERT INTO responses (thread_id, customer_id, ticket_id, reply, citations) '
                'VALUES (%s, %s, %s, %s, %s)',
                (thread_id, customer_id, ticket_id, reply, Jsonb(citations)),
            )

    async def save_refund_response(
        self,
        thread_id: str,
        reply: str,
        citations: list[str],
        customer_id: str | None = None,
    ) -> str:
        async with self.pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute('SELECT reply FROM refund_replies WHERE thread_id = %s', (thread_id,))
                existing = await cur.fetchone()
                if existing:
                    return existing['reply']
                await conn.execute(
                    'INSERT INTO refund_replies (thread_id, reply, citations) VALUES (%s, %s, %s)',
                    (thread_id, reply, Jsonb(citations)),
                )
                await conn.execute(
                    'INSERT INTO responses (thread_id, customer_id, ticket_id, reply, citations) '
                    'VALUES (%s, %s, %s, %s, %s)',
                    (thread_id, customer_id, None, reply, Jsonb(citations)),
                )
                await conn.execute(
                    'INSERT INTO actions_log (thread_id, customer_id, action, payload, result) '
                    'VALUES (%s, %s, %s, %s, %s)',
                    (
                        thread_id,
                        customer_id,
                        'send_reply',
                        Jsonb({'thread_id': thread_id}),
                        Jsonb({'delivered': True, 'channel': 'simulated_support_reply', 'length': len(reply)}),
                    ),
                )
                return reply
