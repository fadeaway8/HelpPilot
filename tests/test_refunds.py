"""Async acceptance, real PostgreSQL queue recovery and graph fault injection."""
import argparse
import asyncio
from contextlib import redirect_stdout
from dataclasses import replace
import gc
import io
import os
from pathlib import Path
import socket
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import uuid
from weakref import WeakValueDictionary

from fastapi import FastAPI, Request
import httpx
from langchain_core.messages import AIMessage
from langgraph.types import Command
from psycopg import sql
from psycopg.types.json import Jsonb
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
import uvicorn

from app import main as api
from app.api.refund import router
from app.core.config import BackendSettings
from app.core.operations import thread_operation
from app.core.persistence import open_checkpointer
from app.core.redis_lock import AsyncRedisLock
from app.core.refunds import RefundProblem, RefundStore, money, request_hash
from app.services.refund_worker import RefundWorker, process_refund_ticket
from helppilot import config, db, graph, seed


class MemoryRedis:
    def __init__(self):
        self.values = {}

    async def set(self, key, token, nx, ex):
        if key in self.values and self.values[key][1] > time.monotonic():
            return False
        self.values[key] = (token, time.monotonic() + ex)
        return True

    async def eval(self, script, count, key, token):
        if key in self.values and self.values[key][0] == token:
            del self.values[key]
            return 1
        return 0


class RefundModel:
    def __init__(self, model, order_id):
        self.model, self.order_id, self.calls = model, order_id, 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if self.model == config.TRIAGE_MODEL:
            return AIMessage(content='{"route":"use_tools"}')
        self.calls += 1
        if self.calls == 1:
            return AIMessage(content='', tool_calls=[dict(id='draft', type='tool_call', name='create_refund_draft',
                                                        args={'order_id': self.order_id, 'amount': 129.99})])
        return AIMessage(content='A specialist is reviewing your request.')


class RedisLockTests(unittest.IsolatedAsyncioTestCase):
    async def test_expired_owner_cannot_delete_successor_lock(self):
        redis = MemoryRedis()
        first, second = AsyncRedisLock(redis, 'test-lock'), AsyncRedisLock(redis, 'test-lock')
        self.assertTrue(await first.acquire())
        self.assertFalse(await second.acquire())
        redis.values.clear()
        self.assertTrue(await second.acquire())
        await first.release()
        self.assertEqual(redis.values['test-lock'][0], second.token)
        await second.release()
        self.assertNotIn('test-lock', redis.values)

    async def test_money_rejects_invalid_values(self):
        for value in (0, -1, 'NaN', 'Infinity', '1.001', '100000000', None):
            with self.assertRaises(RefundProblem):
                money(value)


@unittest.skipUnless(os.getenv('TEST_POSTGRES_URI') and os.getenv('TEST_REDIS_URL'),
                     'Set TEST_POSTGRES_URI and TEST_REDIS_URL for real infrastructure tests.')
class PostgresRefundTests(unittest.IsolatedAsyncioTestCase):
    def _setupAsyncioRunner(self):
        self._asyncioRunner = asyncio.Runner(debug=True, loop_factory=asyncio.SelectorEventLoop)

    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(gc.collect)
        self.enterContext(patch.object(config, 'DB_PATH', Path(directory.name) / 'business.sqlite'))
        self.enterContext(patch.object(graph, '_llm', side_effect=lambda model: RefundModel(model, self.order)))
        self.enterContext(patch('app.services.refund_worker.logger.exception'))
        self.enterContext(patch('app.services.refund_worker.logger.error'))
        self.enterContext(patch('app.api.refund.logger.exception'))
        with redirect_stdout(io.StringIO()):
            seed.seed_sqlite()
        self.settings = BackendSettings(db_uri=os.environ['TEST_POSTGRES_URI'], pool_max_size=8,
                                        refund_sweep_interval=0.02, refund_attempt_timeout=5,
                                        refund_lease_seconds=10, shutdown_timeout=0.1)
        self.persistence = open_checkpointer(self.settings)
        self.saver, self.pool = await self.persistence.__aenter__()
        self.addAsyncCleanup(self.close_pool)
        self.store = RefundStore(self.pool)
        await self.store.setup()
        self.redis = Redis.from_url(os.environ['TEST_REDIS_URL'])
        self.addAsyncCleanup(self.redis.aclose)
        self.thread = 'pg-refund-' + uuid.uuid4().hex
        self.order = 'ORD-' + uuid.uuid4().hex
        self.extra_threads = []
        self.workers = []
        self.addAsyncCleanup(self.cleanup_rows)
        self.addAsyncCleanup(self.close_workers)
        with db.get_conn() as conn:
            conn.execute("UPDATE orders SET id = ? WHERE id = 'ORD-5001'", (self.order,))
        db.create_thread(self.thread, 'CUST-1001', 'postgres')
        self.agent = graph.build_graph(self.saver, refund_store=self.store)
        self.app = self.make_app()
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url='http://test'))
        result = await graph.arun_turn('Refund please', 'CUST-1001', self.thread, app=self.agent)
        self.assertEqual(result['status'], 'interrupted')

    def make_app(self):
        app = FastAPI()
        app.include_router(router)
        app.include_router(api.router)
        app.include_router(api.router, prefix='/api')
        app.add_exception_handler(RefundProblem, api.refund_problem)
        app.state.settings = self.settings
        app.state.refunds, app.state.pool, app.state.redis = self.store, self.pool, self.redis
        app.state.thread_locks = WeakValueDictionary()
        app.state.graph = self.agent
        app.state.refund_worker = RefundWorker(app)
        self.workers.append(app.state.refund_worker)
        return app

    async def close_pool(self):
        await self.persistence.__aexit__(None, None, None)

    async def close_workers(self):
        for worker in self.workers:
            await worker.close()

    async def cleanup_rows(self):
        for thread in [self.thread, *self.extra_threads]:
            async with self.pool.connection() as conn:
                for table in ('refund_executions', 'refund_requests', 'refund_tickets'):
                    await conn.execute(f'DELETE FROM {table} WHERE thread_id = %s', (thread,))
            await self.saver.adelete_thread(thread)

    def body(self, **overrides):
        result = dict(thread_id=self.thread, action='approve', approver_id='staff', reason='')
        result.update(overrides)
        return result

    async def post(self, key='key-1', body=None, client=None):
        return await (client or self.client).post('/api/v1/refund/approve', json=body or self.body(),
                                                headers={'X-Idempotency-Key': key})

    def audit_count(self, action):
        with db.get_conn() as conn:
            return conn.execute('SELECT COUNT(*) FROM actions_log WHERE thread_id = ? AND action = ?',
                                (self.thread, action)).fetchone()[0]

    async def receipt_count(self):
        async with self.pool.connection() as conn:
            cursor = await conn.execute('SELECT COUNT(*) AS count FROM refund_executions WHERE thread_id = %s', (self.thread,))
            return (await cursor.fetchone())['count']

    async def force_due(self, *, expire_lease=False, thread=None):
        async with self.pool.connection() as conn:
            await conn.execute(
                "UPDATE refund_tickets SET next_attempt_at = NOW() - INTERVAL '1 second' "
                + (", lease_until = NOW() - INTERVAL '1 second' " if expire_lease else '')
                + 'WHERE thread_id = %s', (thread or self.thread,),
            )

    async def compensate(self, worker=None):
        await self.force_due()
        worker = worker or self.app.state.refund_worker
        await worker.sweep_once()
        await worker.join()

    async def wait_terminal(self):
        async with asyncio.timeout(5):
            while (await self.store.get_ticket(self.thread))['status'] == 'PROCESSING':
                await asyncio.sleep(0.01)

    async def test_ten_concurrent_decisions_and_identical_retry(self):
        results = await asyncio.gather(*(self.post(f'key-{i}') for i in range(10)))
        self.assertEqual(sorted(r.status_code for r in results), [202] + [409] * 9)
        winner = next(i for i, r in enumerate(results) if r.status_code == 202)
        self.assertEqual(results[winner].json()['status'], 'PROCESSING')
        await self.app.state.refund_worker.join()
        first, second = await self.post(f'key-{winner}'), await self.post(f'key-{winner}')
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json(), second.json())
        self.assertEqual(first.json()['status'], 'COMPLETED')
        self.assertEqual(await self.receipt_count(), 1)
        self.assertEqual(self.audit_count('send_reply'), 1)
        self.assertEqual((await self.store.get_ticket(self.thread))['version'], 3)

    async def test_202_does_not_wait_for_graph_or_hold_redis_lock(self):
        gate, started = asyncio.Event(), asyncio.Event()
        original = self.agent.ainvoke

        async def slow(*args, **kwargs):
            started.set()
            await gate.wait()
            return await original(*args, **kwargs)
        try:
            with patch.object(self.agent, 'ainvoke', side_effect=slow):
                result = await asyncio.wait_for(self.post(), timeout=1)
                self.assertEqual(result.status_code, 202)
                self.assertEqual(result.headers['location'], f'/api/v1/refund/{self.thread}')
                await asyncio.wait_for(started.wait(), timeout=2)
                import hashlib
                key = 'lock:refund:accept:' + hashlib.sha256(self.thread.encode()).hexdigest()
                self.assertIsNone(await self.redis.get(key))
                self.assertEqual((await self.post()).status_code, 202)
                self.assertEqual((await self.post('another')).status_code, 409)
                status = (await self.client.get(f'/api/v1/threads/{self.thread}')).json()
                self.assertEqual(status['status'], 'processing_refund')
                self.assertIsNone(status['pending_approval'])
                self.assertEqual((await self.client.get('/api/v1/approvals')).json(), [])
                message = await self.client.post(f'/api/v1/threads/{self.thread}/messages', json={'content': 'hello'})
                self.assertEqual(message.status_code, 409)
                gate.set()
                await self.app.state.refund_worker.join()
        finally:
            gate.set()

    async def test_key_is_bound_to_action_actor_reason_and_thread(self):
        self.assertEqual((await self.post()).status_code, 202)
        for change in ({'action': 'reject'}, {'approver_id': 'other'}, {'reason': 'other'}, {'thread_id': 'other'}):
            self.assertEqual((await self.post(body=self.body(**change))).status_code, 409)

    async def test_rejection_is_async_and_never_executes_refund(self):
        body = self.body(action='reject', reason='Not eligible')
        self.assertEqual((await self.post(body=body)).status_code, 202)
        await self.app.state.refund_worker.join()
        result = await self.post(body=body)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['status'], 'REJECTED')
        self.assertIn('Not eligible', result.json()['final_reply'])
        self.assertEqual(await self.receipt_count(), 0)

    async def test_lost_fast_path_recovers_after_pool_and_graph_restart_without_client_retry(self):
        with patch.object(self.app.state.refund_worker, 'schedule', return_value=False):
            self.assertEqual((await self.post()).status_code, 202)
        await self.persistence.__aexit__(None, None, None)
        self.assertTrue(self.pool.closed)
        self.persistence = open_checkpointer(self.settings)
        self.saver, self.pool = await self.persistence.__aenter__()
        self.store = RefundStore(self.pool)
        self.agent = graph.build_graph(self.saver, refund_store=self.store)
        other = self.make_app()
        await self.force_due()
        other.state.refund_worker.start()
        await self.wait_terminal()
        self.assertEqual((await self.store.get_request('key-1'))['state'], 'DONE')
        self.assertEqual(await self.receipt_count(), 1)

    async def test_two_workers_fast_path_and_sweeper_execute_once(self):
        with patch.object(self.app.state.refund_worker, 'schedule', return_value=False):
            self.assertEqual((await self.post()).status_code, 202)
        other = self.make_app()
        self.app.state.refund_worker.schedule(self.thread, fast=True)
        other.state.refund_worker.schedule(self.thread, fast=True)
        await asyncio.gather(self.app.state.refund_worker.join(), other.state.refund_worker.join())
        self.assertEqual(await self.receipt_count(), 1)
        self.assertEqual((await self.store.get_ticket(self.thread))['retry_count'], 0)

    async def test_expired_job_lease_cannot_reenter_a_live_graph(self):
        gate, started = asyncio.Event(), asyncio.Event()
        original = self.agent.ainvoke

        async def slow(*args, **kwargs):
            started.set()
            await gate.wait()
            return await original(*args, **kwargs)
        try:
            with patch.object(self.agent, 'ainvoke', side_effect=slow):
                await self.post()
                await asyncio.wait_for(started.wait(), timeout=2)
                owner = (await self.store.get_ticket(self.thread))['lease_owner']
                await self.force_due(expire_lease=True)
                other = self.make_app()
                await other.state.refund_worker.sweep_once()
                await other.state.refund_worker.join()
                self.assertEqual((await self.store.get_ticket(self.thread))['lease_owner'], owner)
                gate.set()
                await self.app.state.refund_worker.join()
        finally:
            gate.set()
        self.assertEqual(await self.receipt_count(), 1)

    async def test_payment_commit_then_failure_is_compensated_without_repaying(self):
        original = self.store.execute_refund

        async def crash(thread):
            await original(thread)
            raise RuntimeError('crash after payment')
        with patch.object(self.store, 'execute_refund', side_effect=crash):
            self.assertEqual((await self.post()).status_code, 202)
            await self.app.state.refund_worker.join()
        self.assertEqual(await self.receipt_count(), 1)
        self.assertEqual((await self.store.get_ticket(self.thread))['status'], 'PROCESSING')
        await self.compensate()
        self.assertEqual((await self.store.get_ticket(self.thread))['status'], 'COMPLETED')
        self.assertEqual(await self.receipt_count(), 1)

    async def test_crash_during_approval_replay_reuses_original_approval(self):
        original = db.decide_approval

        def crash(*args):
            original(*args)
            raise RuntimeError('mirror crash')
        with patch.object(db, 'decide_approval', side_effect=crash):
            await self.post()
            await self.app.state.refund_worker.join()
        get_state = self.agent.aget_state

        async def without_next(*args, **kwargs):
            state = await get_state(*args, **kwargs)
            return state._replace(next=()) if any(task.error is not None for task in state.tasks) else state
        with patch.object(self.agent, 'aget_state', side_effect=without_next):
            with patch.object(self.agent, 'ainvoke', wraps=self.agent.ainvoke) as invoke:
                await self.compensate()
        invoke.assert_awaited_once_with(None, config={'configurable': {'thread_id': self.thread}})
        with db.get_conn() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM approvals WHERE thread_id = ?', (self.thread,)).fetchone()[0], 1)
        self.assertEqual(await self.receipt_count(), 1)

    async def test_reply_commit_then_failure_does_not_send_twice(self):
        original = db.save_refund_response

        def crash(*args):
            original(*args)
            raise RuntimeError('crash after delivery')
        with patch.object(db, 'save_refund_response', side_effect=crash):
            await self.post()
            await self.app.state.refund_worker.join()
        await self.compensate()
        self.assertEqual(self.audit_count('send_reply'), 1)
        self.assertEqual(await self.receipt_count(), 1)

    async def test_completed_graph_before_final_transaction_recovers_without_graph_reexecution(self):
        with patch.object(self.store, 'finish', side_effect=RuntimeError('crash before final commit')):
            await self.post()
            await self.app.state.refund_worker.join()
        self.assertEqual((await self.store.get_ticket(self.thread))['status'], 'PROCESSING')
        with patch.object(self.agent, 'ainvoke', wraps=self.agent.ainvoke) as invoke:
            await self.compensate()
        invoke.assert_not_awaited()
        self.assertEqual((await self.store.get_request('key-1'))['state'], 'DONE')

    async def test_exhausted_retries_are_failed_and_require_manual_review(self):
        with patch.object(self.agent, 'ainvoke', side_effect=RuntimeError('persistent failure')):
            await self.post()
            await self.app.state.refund_worker.join()
            for _ in range(2):
                await self.compensate()
        ticket = await self.store.get_ticket(self.thread)
        self.assertEqual((ticket['status'], ticket['retry_count']), ('FAILED', 3))
        status = (await self.client.get(f'/api/v1/refund/{self.thread}')).json()
        self.assertTrue(status['manual_review_required'])
        self.assertEqual((await self.post()).json()['status'], 'FAILED')
        self.assertEqual((await self.post('new-key')).status_code, 409)
        self.assertEqual(await self.receipt_count(), 0)
        await self.force_due()
        self.assertEqual(await self.store.find_due(20), [])
        message = await self.client.post(f'/api/v1/threads/{self.thread}/messages', json={'content': 'hello'})
        self.assertEqual(message.status_code, 409)

    async def test_attempt_timeout_is_retryable_and_does_not_fail_the_http_request(self):
        self.app.state.settings = replace(self.settings, refund_attempt_timeout=0.03)

        async def hang(*args, **kwargs):
            await asyncio.sleep(60)
        with patch.object(self.agent, 'ainvoke', side_effect=hang):
            self.assertEqual((await self.post()).status_code, 202)
            await self.app.state.refund_worker.join()
        self.assertEqual((await self.store.get_ticket(self.thread))['last_error'], 'TimeoutError')
        self.app.state.settings = self.settings
        await self.compensate()
        self.assertEqual((await self.store.get_ticket(self.thread))['status'], 'COMPLETED')

    async def test_orphaned_persisted_lease_waits_for_expiry_then_recovers(self):
        with patch.object(self.app.state.refund_worker, 'schedule', return_value=False):
            await self.post()
        token = uuid.uuid4().hex
        self.assertIsNotNone(await self.store.claim(self.thread, token, 10, fast=True))
        await self.force_due()
        await self.app.state.refund_worker.sweep_once()
        await self.app.state.refund_worker.join()
        self.assertEqual((await self.store.get_ticket(self.thread))['lease_owner'], token)
        await self.force_due(expire_lease=True)
        await self.app.state.refund_worker.sweep_once()
        await self.app.state.refund_worker.join()
        self.assertEqual((await self.store.get_ticket(self.thread))['status'], 'COMPLETED')
        self.assertEqual(await self.receipt_count(), 1)

    async def test_rejected_decision_is_preserved_during_compensation(self):
        original = db.decide_approval

        def crash(*args):
            original(*args)
            raise RuntimeError('reject mirror crash')
        with patch.object(db, 'decide_approval', side_effect=crash):
            await self.post(body=self.body(action='reject', reason='Not eligible'))
            await self.app.state.refund_worker.join()
        self.assertEqual((await self.store.get_ticket(self.thread))['action'], 'reject')
        await self.compensate()
        self.assertEqual((await self.store.get_ticket(self.thread))['status'], 'REJECTED')
        self.assertEqual(await self.receipt_count(), 0)

    async def test_capacity_limit_keeps_overflow_job_durable_until_scanned(self):
        from scripts.prepare_refund_acceptance import prepare_fixture
        worker = self.app.state.refund_worker
        worker.capacity = 1
        gate, started = asyncio.Event(), asyncio.Event()
        original = self.agent.ainvoke

        async def slow(inputs, config):
            if config['configurable']['thread_id'] == self.thread:
                started.set()
                await gate.wait()
            return await original(inputs, config=config)
        try:
            with patch.object(self.agent, 'ainvoke', side_effect=slow):
                await self.post()
                await asyncio.wait_for(started.wait(), timeout=2)
                fixture = await prepare_fixture(Request({'type': 'http', 'app': self.app, 'headers': []}))
                other_thread = fixture['thread_id']
                self.extra_threads.append(other_thread)
                self.assertEqual((await self.post('overflow-key', self.body(thread_id=other_thread))).status_code, 202)
                self.assertEqual(len(worker.tasks), 1)
                self.assertEqual((await self.store.get_ticket(other_thread))['status'], 'PROCESSING')
                gate.set()
                await worker.join()
        finally:
            gate.set()
        await self.force_due(thread=other_thread)
        await worker.sweep_once()
        await worker.join()
        self.assertEqual((await self.store.get_ticket(other_thread))['status'], 'COMPLETED')

    async def test_shutdown_cancels_tracked_job_and_another_worker_compensates(self):
        started = asyncio.Event()

        async def hang(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()
        with patch.object(self.agent, 'ainvoke', side_effect=hang):
            await self.post()
            await asyncio.wait_for(started.wait(), timeout=2)
            await self.app.state.refund_worker.close()
        ticket = await self.store.get_ticket(self.thread)
        self.assertEqual(ticket['status'], 'PROCESSING')
        self.assertIsNone(ticket['lease_owner'])
        self.assertEqual(ticket['retry_count'], 0)
        self.assertFalse(self.app.state.refund_worker.tasks)
        other = self.make_app()
        await other.state.refund_worker.sweep_once()
        await other.state.refund_worker.join()
        self.assertEqual((await self.store.get_ticket(self.thread))['status'], 'COMPLETED')

    async def test_scanner_survives_transient_database_failure(self):
        with patch.object(self.app.state.refund_worker, 'schedule', return_value=False):
            await self.post()
        await self.force_due()
        original = self.store.find_due
        calls = 0

        async def fail_once(limit):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError('database temporarily unavailable')
            return await original(limit)
        with patch.object(self.store, 'find_due', side_effect=fail_once):
            self.app.state.refund_worker.start()
            await self.wait_terminal()
        self.assertGreaterEqual(calls, 2)
        self.assertEqual(await self.receipt_count(), 1)

    async def test_invalid_checkpoint_never_accepts_a_decision(self):
        from types import SimpleNamespace
        with patch.object(self.agent, 'aget_state', return_value=SimpleNamespace(next=(), tasks=(), values={})):
            self.assertEqual((await self.post()).status_code, 409)
        self.assertIsNone(await self.store.get_request('key-1'))

    async def test_redis_outage_before_acceptance_is_503_but_worker_needs_no_redis(self):
        with patch.object(self.redis, 'set', side_effect=RedisConnectionError('offline')):
            self.assertEqual((await self.post()).status_code, 503)
        self.assertEqual((await self.store.get_ticket(self.thread))['status'], 'PENDING')
        with patch.object(self.app.state.refund_worker, 'schedule', return_value=False):
            self.assertEqual((await self.post()).status_code, 202)
        with patch.object(self.redis, 'set', side_effect=RedisConnectionError('offline')):
            self.assertEqual((await self.post()).status_code, 202)
            await self.app.state.refund_worker.join()
        self.assertEqual((await self.store.get_ticket(self.thread))['status'], 'COMPLETED')

    async def test_missing_ticket_and_invalid_header(self):
        self.assertEqual((await self.post(body=self.body(thread_id='missing'))).status_code, 404)
        for headers in ({}, {'X-Idempotency-Key': ' '}, {'X-Idempotency-Key': 'x' * 65}):
            response = await self.client.post('/api/v1/refund/approve', json=self.body(), headers=headers)
            self.assertEqual(response.status_code, 422)

    async def test_resume_payload_cannot_bypass_pending_database_decision(self):
        with self.assertRaises(RefundProblem):
            await self.agent.ainvoke(Command(resume={'approved': True}), {'configurable': {'thread_id': self.thread}})
        self.assertEqual((await self.store.get_ticket(self.thread))['status'], 'PENDING')
        self.assertEqual(await self.receipt_count(), 0)

    async def test_cas_rollback_and_execution_receipt_uniqueness(self):
        ticket = await self.store.get_ticket(self.thread)
        stale = dict(ticket, version=0)
        fingerprint = request_hash(self.thread, 'approve', 'staff', '')
        with self.assertRaises(RefundProblem):
            await self.store.decide(stale, 'stale-key', fingerprint, 'approve', 'staff', '')
        self.assertIsNone(await self.store.get_request('stale-key'))
        await self.store.decide(ticket, 'key-1', fingerprint, 'approve', 'staff', '')
        with self.assertRaises(RefundProblem):
            await self.store.decide(ticket, 'other', fingerprint, 'reject', 'staff', '')
        results = await asyncio.gather(*(self.store.execute_refund(self.thread) for _ in range(10)))
        self.assertEqual(sum(created for _, created in results), 1)
        self.assertEqual((await self.store.get_ticket(self.thread))['status'], 'PROCESSING')
        await self.compensate()
        self.assertEqual((await self.store.get_ticket(self.thread))['status'], 'COMPLETED')

    async def test_lease_claim_is_atomic_and_stale_owner_cannot_finish(self):
        with patch.object(self.app.state.refund_worker, 'schedule', return_value=False):
            await self.post()
        tokens = [uuid.uuid4().hex for _ in range(10)]
        claims = await asyncio.gather(*(self.store.claim(self.thread, token, 10, fast=True) for token in tokens))
        self.assertEqual(sum(ticket is not None for ticket in claims), 1)
        owner = (await self.store.get_ticket(self.thread))['lease_owner']
        self.assertIsNone(await self.store.fail_attempt(self.thread, 'wrong-owner', 'Error', 3, 30))
        with self.assertRaises(RefundProblem):
            await self.store.finish('key-1', {'status': 'COMPLETED', 'thread_id': self.thread, 'final_reply': 'fake'}, 'wrong-owner')
        await self.store.release_claim(self.thread, owner)
        await self.compensate()
        self.assertEqual(await self.receipt_count(), 1)

    async def test_legacy_approval_paths_share_async_service(self):
        approval = (await self.store.get_ticket(self.thread))['approval_id']
        response = await self.client.post(f'/api/v1/approvals/{approval}/decision', json={'approved': True, 'decided_by': 'staff'})
        self.assertEqual(response.status_code, 202, response.text)
        await self.app.state.refund_worker.join()
        replay = await self.client.post(f'/v1/approvals/{approval}/decision', json={'approved': True, 'decided_by': 'staff'})
        self.assertEqual(replay.status_code, 200)
        self.assertEqual(replay.json()['status'], 'COMPLETED')

    async def test_lifespan_sweeper_recovers_a_lost_fast_path(self):
        with patch.object(self.app.state.refund_worker, 'schedule', return_value=False):
            await self.post()
        await self.force_due()
        other = FastAPI()
        with patch.object(api, 'BackendSettings', return_value=self.settings):
            async with api.lifespan(other):
                await self.wait_terminal()
                self.assertEqual((await self.store.get_request('key-1'))['state'], 'DONE')
            self.assertTrue(other.state.pool.closed)
            self.assertTrue(other.state.refund_worker.sweeper.done())

    async def test_acceptance_fixture_uses_real_approval_without_models(self):
        from scripts.prepare_refund_acceptance import prepare_fixture
        request = Request({'type': 'http', 'app': self.app, 'headers': []})
        with patch.object(graph, '_llm', side_effect=AssertionError('Fixture must not call a model')):
            fixture = await prepare_fixture(request)
            self.extra_threads.append(fixture['thread_id'])
            self.assertEqual(fixture['status'], 'waiting_approval')
            response = await self.post('fixture-key', self.body(thread_id=fixture['thread_id']))
            self.assertEqual(response.status_code, 202)
            await self.app.state.refund_worker.join()
            self.assertEqual((await self.store.get_ticket(fixture['thread_id']))['status'], 'COMPLETED')

    async def test_async_concurrency_cli_bypasses_invalid_proxy(self):
        from scripts.check_refund_concurrency import check
        sock = socket.socket()
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
        sock.setblocking(False)
        server = uvicorn.Server(uvicorn.Config(self.app, lifespan='off', log_level='critical'))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if task.done():
                        await task
                    await asyncio.sleep(0.01)
            env = {name: 'http://127.0.0.1:1' for name in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy')}
            env.update(NO_PROXY='', no_proxy='')
            args = argparse.Namespace(base_url=f'http://127.0.0.1:{port}', thread_id=self.thread,
                                      action='approve', approver_id='staff-cli', reason='', poll_timeout=5)
            output = io.StringIO()
            with patch.dict(os.environ, env), redirect_stdout(output):
                await check(args)
            self.assertIn('PASS:', output.getvalue())
            self.assertEqual(await self.receipt_count(), 1)
        finally:
            server.should_exit = True
            try:
                await asyncio.wait_for(task, timeout=10)
            finally:
                sock.close()

    async def test_upgrade_preserves_done_responses_and_recovers_old_inflight_decisions(self):
        schema = 'refund_upgrade_' + uuid.uuid4().hex
        async with self.pool.connection() as conn:
            await conn.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
        try:
            parts = urlsplit(self.settings.db_uri)
            query = dict(parse_qsl(parts.query), options='-csearch_path=' + schema)
            scoped = replace(self.settings, db_uri=urlunsplit(parts._replace(query=urlencode(query))))
            async with open_checkpointer(scoped) as (_, pool):
                async with pool.connection() as conn:
                    await conn.execute(Path('tests/fixtures/refund_schema_sync.sql').read_text(encoding='utf-8'), prepare=False)
                    for thread, status, state in [('old-done','COMPLETED','DONE'), ('old-approve','APPROVED','PROCESSING'),
                                                  ('old-reject','REJECTED','PROCESSING')]:
                        response = {'status': 'COMPLETED', 'thread_id': thread, 'final_reply': 'saved'} if state == 'DONE' else None
                        await conn.execute('INSERT INTO refund_tickets (thread_id,order_id,amount,status,version,idempotency_key) '
                                           'VALUES (%s,%s,1,%s,3,%s)', (thread, thread, status, thread))
                        await conn.execute('INSERT INTO refund_requests (idempotency_key,thread_id,request_hash,action,approver_id,reason,state,response) '
                                           'VALUES (%s,%s,%s,%s,%s,%s,%s,%s)',
                                           (thread, thread, '0'*64, 'reject' if thread == 'old-reject' else 'approve', 'staff', '', state,
                                            Jsonb(response) if response else None))
                store = RefundStore(pool)
                await store.setup()
                await store.setup()
                self.assertEqual((await store.get_request('old-done'))['response']['final_reply'], 'saved')
                self.assertEqual((await store.get_ticket('old-done'))['status'], 'COMPLETED')
                self.assertEqual((await store.get_ticket('old-approve'))['status'], 'PROCESSING')
                self.assertEqual((await store.get_ticket('old-reject'))['action'], 'reject')
                self.assertEqual(set(await store.find_due(20)), {'old-approve','old-reject'})
        finally:
            async with self.pool.connection() as conn:
                await conn.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))
