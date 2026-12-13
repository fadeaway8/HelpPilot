"""Unit and PostgreSQL/Redis integration checks for HelpPilot engineering & Alibaba Agent upgrades."""
import asyncio
from contextlib import asynccontextmanager
import gc
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import uuid

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from psycopg import AsyncConnection, sql
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app import main as api
from app.core.business import BusinessStore
from app.core.config import BackendSettings
from app.core.memory import compact_history, extract_durable_facts
from app.core.monitoring import metrics
from app.core.operations import acquire_thread
from app.core.payment_gateway import PaymentAmbiguousError, SimulatedPaymentGateway
from app.core.persistence import open_checkpointer
from app.core.redis_lock import AsyncRedisLock
from app.core.refunds import RefundStore
from app.rag.text import chunk_text
from helppilot import config, db, graph


class ScriptedChatModel(BaseChatModel):
    responses: list[str]

    @property
    def _llm_type(self) -> str:
        return 'scripted-test'

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = self.responses.pop(0) if self.responses else '{}'
        return ChatResult(generations=[ChatGeneration(message=AIMessage(
            content=text,
            usage_metadata={'input_tokens': 50, 'output_tokens': 20, 'total_tokens': 70},
        ))])


class MemoryAndChunkTests(unittest.TestCase):
    def test_extract_durable_facts_and_compact_history(self):
        facts = extract_durable_facts('Please contact me via email about SKU-9021 with express shipping.')
        self.assertIn('Preferred contact channel: email.', facts)
        self.assertIn('Inquired about product SKU-9021.', facts)
        self.assertIn('Prefers express shipping when available.', facts)

        msgs = [HumanMessage(content=f'msg {i}') if i % 2 == 0 else AIMessage(content=f'ans {i}') for i in range(12)]
        recent, summary = compact_history(msgs, limit=8)
        self.assertEqual(len(recent), 8)
        self.assertIn('Summary of 4 earlier messages', summary)
        self.assertIn('msg 0', summary)

    def test_chunk_text_supports_sliding_overlap(self):
        text = 'First sentence is here. Second sentence is also quite long. Third sentence completes the paragraph.'
        no_overlap = chunk_text(text, max_chars=45, overlap_chars=0)
        with_overlap = chunk_text(text, max_chars=45, overlap_chars=15)
        self.assertGreaterEqual(len(with_overlap), len(no_overlap))
        self.assertTrue(any(len(c) <= 45 for c in with_overlap))


class StructuredOutputAndEndpointsTests(unittest.IsolatedAsyncioTestCase):
    async def test_triage_self_corrects_malformed_json_and_tracks_tokens(self):
        before = metrics.snapshot()
        bad_then_good = ScriptedChatModel(responses=['not-json', '{"route": "answer_directly", "reason": "FAQ"}'])
        with patch.object(graph, '_llm', return_value=bad_then_good):
            result = await graph.atriage_node({'messages': [HumanMessage(content='What are your hours?')]})
        self.assertEqual(result['route'], 'answer_directly')
        after = metrics.snapshot()
        self.assertGreater(after['estimated_cost_usd'], before['estimated_cost_usd'])
        self.assertGreater(after['estimated_routing_savings_usd'], before['estimated_routing_savings_usd'])

    def test_mcp_and_metrics_and_memory_endpoints(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            with patch.object(config, 'DB_PATH', tmp_path / 'biz.sqlite'), \
                 patch.object(config, 'CHECKPOINT_DB_PATH', tmp_path / 'ckpt.sqlite'), \
                 patch.dict(os.environ, {'DB_URI': '', 'MOCK_LLM': 'true', 'MOCK_LLM_TTFT_MS': '1', 'MOCK_LLM_TOKEN_INTERVAL_MS': '1'}):
                with TestClient(api.app) as client:
                    with db.get_conn() as conn:
                        conn.execute('INSERT INTO customers (id,name,email,created_at) VALUES (?,?,?,?)',
                                     ('CUST-1001', 'Alice', 'a@example.com', db.now()))
                        conn.execute('INSERT INTO orders (id,customer_id,item,amount,status,created_at) VALUES (?,?,?,?,?,?)',
                                     ('ORD-1', 'CUST-1001', 'Headphones', 99.0, 'lost', db.now()))
                    tools_resp = client.get('/api/v1/mcp/tools')
                    self.assertEqual(tools_resp.status_code, 200)
                    names = {t['name'] for t in tools_resp.json()['tools']}
                    self.assertEqual(names, {'check_refund_policy', 'get_order', 'get_tracking'})

                    call_resp = client.post('/api/v1/mcp/call', json={'name': 'get_order', 'arguments': {'order_id': 'ORD-1'}})
                    self.assertEqual(call_resp.status_code, 200)
                    self.assertFalse(call_resp.json()['isError'])
                    self.assertEqual(client.post('/api/v1/mcp/call', json={'name': 'issue_refund', 'arguments': {}}).status_code, 404)

                    stream_resp = client.post('/api/v1/chat/stream', json={
                        'thread_id': 'mem-thread',
                        'customer_id': 'CUST-1001',
                        'message': 'Please contact me via email about SKU-9021',
                    })
                    self.assertEqual(stream_resp.status_code, 200)
                    mem_resp = client.get('/api/v1/customers/CUST-1001/memory')
                    self.assertEqual(mem_resp.status_code, 200)
                    facts = [f['fact'] for f in mem_resp.json()['facts']]
                    self.assertIn('Preferred contact channel: email.', facts)
                    self.assertIn('Inquired about product SKU-9021.', facts)

                    metrics_json = client.get('/metrics')
                    self.assertEqual(metrics_json.status_code, 200)
                    self.assertIn('estimated_routing_savings_usd', metrics_json.json())
                    metrics_prom = client.get('/metrics?format=prometheus')
                    self.assertEqual(metrics_prom.status_code, 200)
                    self.assertIn('helppilot_http_requests_total', metrics_prom.text)
                gc.collect()


class FakeRedis:
    def __init__(self):
        self.keys = {}

    async def set(self, key, token, nx, ex):
        if key in self.keys:
            return False
        self.keys[key] = token
        return True

    async def eval(self, script, count, key, token, *extra):
        if 'expire' in script:
            return 1 if self.keys.get(key) == token else 0
        if self.keys.get(key) == token:
            del self.keys[key]
            return 1
        return 0


class SSEDoesNotExhaustWriterSlotsTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_acquire_thread_does_not_block_on_writer_slots(self):
        app = FastAPI()
        app.state.thread_locks = {}
        app.state.refunds = object()
        app.state.redis = FakeRedis()
        app.state.writer_slots = asyncio.Semaphore(1)
        # Exhaust the single DB writer slot completely (simulating refund workers busy).
        await app.state.writer_slots.acquire()
        request = Request({'type': 'http', 'app': app, 'headers': []})
        lease = await asyncio.wait_for(acquire_thread(request, 'chat-concurrent-1'), timeout=0.5)
        await lease.release()

    async def test_redis_lock_renew_checks_owner_token(self):
        redis = FakeRedis()
        lock1 = AsyncRedisLock(redis, 'k', expire_seconds=10)
        lock2 = AsyncRedisLock(redis, 'k', expire_seconds=10)
        self.assertTrue(await lock1.acquire())
        self.assertTrue(await lock1.renew())
        self.assertFalse(await lock2.renew())
        await lock1.release()
        self.assertFalse(await lock1.renew())


@unittest.skipUnless(os.getenv('TEST_POSTGRES_URI'), 'Set TEST_POSTGRES_URI for PostgreSQL integration tests.')
class PostgresBusinessAndGatewayTests(unittest.IsolatedAsyncioTestCase):
    def _setupAsyncioRunner(self):
        self._asyncioRunner = asyncio.Runner(debug=True, loop_factory=asyncio.SelectorEventLoop)

    async def asyncSetUp(self):
        uri = os.environ['TEST_POSTGRES_URI']
        self.admin = await AsyncConnection.connect(uri, autocommit=True, row_factory=dict_row, prepare_threshold=None)
        self.addAsyncCleanup(self.admin.close)
        self.schema = 'upgrade_test_' + uuid.uuid4().hex
        await self.admin.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(self.schema)))
        self.addAsyncCleanup(self.drop_schema)
        parts = urlsplit(uri)
        query = dict(parse_qsl(parts.query))
        query['options'] = '-csearch_path=' + self.schema + ',public'
        self.scoped_uri = urlunsplit(parts._replace(query=urlencode(query)))
        self.settings = BackendSettings(db_uri=self.scoped_uri, pool_max_size=6, pool_timeout=10)
        self.persistence = open_checkpointer(self.settings)
        self.saver, self.pool = await self.persistence.__aenter__()
        self.addAsyncCleanup(self.close_persistence)

    async def drop_schema(self):
        await self.admin.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(self.schema)))

    async def close_persistence(self):
        await self.persistence.__aexit__(None, None, None)

    async def test_business_store_and_gateway_timeout_reconciliation(self):
        business = BusinessStore(self.pool)
        await business.setup()
        await business.seed_defaults()
        self.assertGreaterEqual(len(await business.list_customers()), 5)

        await business.add_stored_facts('CUST-1001', ['Prefers email contact.', 'Prefers email contact.'])
        facts = [f['fact'] for f in await business.get_stored_facts('CUST-1001')]
        self.assertEqual(facts.count('Prefers email contact.'), 1)

        gateway = SimulatedPaymentGateway(self.pool, fault_mode='timeout_after_commit', delay_ms=0)
        store = RefundStore(self.pool, gateway=gateway)
        await store.setup()

        thread_id = 'gw-' + uuid.uuid4().hex
        order_id = 'ORD-GW-' + uuid.uuid4().hex[:8]
        ticket = await store.ensure_ticket(thread_id, order_id, 129.99)
        await store.decide(ticket, 'key-' + thread_id, '0' * 64, 'approve', 'staff', '', recovery_delay=0)

        # First attempt commits at gateway then raises PaymentAmbiguousError.
        with self.assertRaises(PaymentAmbiguousError):
            await store.execute_refund(thread_id)

        # Retry reconciles via gateway idempotency key and issues zero duplicate payouts.
        result, created = await store.execute_refund(thread_id)
        self.assertTrue(created)
        self.assertEqual(result['gateway_txn_id'], f'GW-{order_id}')
        async with self.pool.connection() as conn:
            cur = await conn.execute('SELECT count(*) AS n FROM payment_gateway_txns WHERE order_id = %s', (order_id,))
            self.assertEqual((await cur.fetchone())['n'], 1)
            cur = await conn.execute('SELECT count(*) AS n FROM refund_executions WHERE order_id = %s', (order_id,))
            self.assertEqual((await cur.fetchone())['n'], 1)
