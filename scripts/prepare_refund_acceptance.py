"""Create a fresh PENDING refund fixture without calling an external model.

Only dedicated test databases and a project tmp/ business-data directory are
accepted. The production graph starts at approval and still requires a normal
human decision through the API. Existing conversations are never overwritten.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit, urlunsplit
import uuid
from weakref import WeakValueDictionary


PROJECT = Path(__file__).resolve().parents[1]


async def prepare_fixture(request, customer_id='CUST-1001'):
    from app.core.operations import thread_operation
    from helppilot import db, graph
    from starlette.concurrency import run_in_threadpool

    thread_id = 'accept-' + uuid.uuid4().hex
    order_id = 'ORD-W2-' + uuid.uuid4().hex[:20]

    business = getattr(request.app.state, 'business', None)
    if business is not None:
        if await business.get_customer(customer_id) is None:
            raise ValueError('Customer not found in the selected PostgreSQL business store. Seed/start API first.')
        async with business.pool.connection() as conn:
            await conn.execute(
                'INSERT INTO orders (id, customer_id, item, amount, status, carrier, last_scan) '
                "VALUES (%s, %s, 'Week 2 acceptance fixture', 129.99, 'lost', 'TEST', 'Lost test package')",
                (order_id, customer_id),
            )
            await conn.execute(
                'INSERT INTO threads (id, customer_id, checkpoint_backend) VALUES (%s, %s, %s)',
                (thread_id, customer_id, 'postgres'),
            )

    def insert_fixture():
        with db.get_conn() as conn:
            if conn.execute('SELECT id FROM customers WHERE id = ?', (customer_id,)).fetchone() is None:
                raise ValueError('Customer not found in the selected business-data directory. Seed that test directory first.')
            conn.execute(
                'INSERT INTO orders (id, customer_id, item, amount, status, carrier, last_scan, created_at) '
                "VALUES (?, ?, 'Week 2 acceptance fixture', 129.99, 'lost', 'TEST', 'Lost test package', ?)",
                (order_id, customer_id, db.now()),
            )
            conn.execute(
                'INSERT INTO threads (id, customer_id, checkpoint_backend, created_at) VALUES (?, ?, ?, ?)',
                (thread_id, customer_id, 'postgres', db.now()),
            )

    async with thread_operation(request, thread_id):
        if business is None:
            await run_in_threadpool(insert_fixture)
        agent = request.app.state.graph
        cfg = {'configurable': {'thread_id': thread_id}}
        state = graph._fresh_turn_state('Week 2 refund acceptance fixture', customer_id, thread_id)
        state.update(
            route='use_tools', proposed_response='A specialist is reviewing this test refund.',
            proposed_action={'action': 'issue_refund', 'order_id': order_id, 'amount': 129.99},
        )
        # Supply controlled Solver output, then run the real approval node.
        # No mocked refund, no approved decision, no model calls.
        await agent.aupdate_state(cfg, state, as_node='solver')
        await agent.ainvoke(None, config=cfg)
        snapshot = await agent.aget_state(cfg)
        ticket = await request.app.state.refunds.get_ticket(thread_id)
        if not ticket or ticket['status'] != 'PENDING' or 'approval' not in snapshot.next:
            raise RuntimeError('Fixture did not reach its real approval interrupt.')
    return {'mode': 'acceptance_fixture', 'status': 'waiting_approval',
            'thread_id': thread_id, 'order_id': order_id, 'customer_id': customer_id,
            'amount': 129.99, 'approval_id': ticket['approval_id']}


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', required=True, help='Dedicated helppilot_w2_*, helppilot_w4_* or helppilot_test database.')
    parser.add_argument('--data-dir', required=True, help='The running API business-data directory below project tmp/.')
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--customer-id', default='CUST-1001')
    args = parser.parse_args(argv)
    if not re.fullmatch(r'helppilot_w[24]_[a-zA-Z0-9_]+|helppilot_test', args.database):
        parser.error('Only a dedicated helppilot_w2_*, helppilot_w4_* or helppilot_test database is allowed.')
    data_dir = Path(args.data_dir).resolve()
    root = (PROJECT / 'tmp').resolve()
    if not data_dir.is_relative_to(root) or data_dir == root:
        parser.error('--data-dir must be a dedicated directory below the project tmp/ directory.')
    if not (data_dir / 'helppilot.db').is_file():
        parser.error('Selected data directory is not seeded (helppilot.db is missing).')
    base = urlsplit(args.base_url)
    if base.scheme != 'http' or base.hostname not in ('localhost', '127.0.0.1', '::1'):
        parser.error('--base-url must point to the local HTTP acceptance API.')
    args.data_dir = data_dir
    return args


async def run(args, database_uri):
    import httpx
    from fastapi import FastAPI, Request
    from redis.asyncio import Redis
    from starlette.concurrency import run_in_threadpool
    from app.agent.graph import build_graph
    from app.core.config import BackendSettings
    from app.core.persistence import open_checkpointer
    from app.core.refunds import RefundStore
    from helppilot import db

    # A proxy should not forward requests to the local acceptance API.
    async with httpx.AsyncClient(base_url=args.base_url, trust_env=False, timeout=20) as client:
        health = await client.get('/health')
        health.raise_for_status()
        if health.json().get('checkpoint_backend') != 'postgres':
            raise ValueError('The local API must use PostgreSQL checkpoints.')
        settings = BackendSettings(db_uri=database_uri)
        await run_in_threadpool(db.init_db)
        async with open_checkpointer(settings) as (checkpointer, pool):
            from app.core.business import BusinessStore
            app = FastAPI()
            app.state.pool = pool
            app.state.business = BusinessStore(pool)
            await app.state.business.setup()
            if await app.state.business.is_empty():
                await app.state.business.seed_defaults()
            app.state.refunds = RefundStore(pool)
            await app.state.refunds.setup()
            app.state.graph = build_graph(checkpointer, app.state.refunds, business_store=app.state.business)
            app.state.thread_locks = WeakValueDictionary()
            app.state.redis = Redis.from_url(settings.redis_url, socket_connect_timeout=3, socket_timeout=3)
            try:
                request = Request({'type': 'http', 'app': app, 'headers': []})
                result = await prepare_fixture(request, args.customer_id)
            finally:
                await app.state.redis.aclose()
        response = await client.get(f"/api/v1/threads/{result['thread_id']}")
        response.raise_for_status()
        approval = response.json().get('pending_approval') or {}
        if response.json().get('status') != 'waiting_approval' or approval.get('id') != result['approval_id']:
            raise RuntimeError('The API cannot see this fixture. Check that its DB_URI and data directory match these arguments.')
        result['api_confirmed'] = True
        return result


def main():
    args = arguments()
    sys.path.insert(0, str(PROJECT))
    from dotenv import load_dotenv
    load_dotenv(PROJECT / '.env')
    source_uri = os.getenv('TEST_POSTGRES_URI') or os.getenv('DB_URI', '')
    parts = urlsplit(source_uri)
    if parts.scheme not in ('postgres', 'postgresql'):
        raise SystemExit('Configure DB_URI or TEST_POSTGRES_URI with the PostgreSQL server credentials first.')
    # Never accept a query override that could defeat the database-name guard.
    from psycopg.conninfo import conninfo_to_dict
    database_uri = urlunsplit(parts._replace(path='/' + args.database))
    if conninfo_to_dict(database_uri).get('dbname') != args.database:
        raise SystemExit('The URI query overrides the requested test database.')
    os.environ['HELPPILOT_DATA_DIR'] = str(args.data_dir)
    os.environ['DB_URI'] = database_uri
    try:
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            result = runner.run(run(args, database_uri))
    except Exception as error:
        # Avoid accidentally printing connection URIs or credentials in a traceback.
        print(f'FAIL: {type(error).__name__}. Check API availability, the selected test database and business-data directory.', file=sys.stderr)
        if isinstance(error, (ValueError, RuntimeError)):
            print(str(error), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
