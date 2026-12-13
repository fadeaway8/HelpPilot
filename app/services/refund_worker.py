"""Bounded fast-path jobs plus durable PostgreSQL compensation."""
import asyncio
import logging
import uuid

from fastapi import HTTPException, Request
from langgraph.types import Command

from app.core.graph_state import failed_nodes, unfinished_nodes
from app.core.operations import thread_operation
from app.core.refunds import RefundProblem

logger = logging.getLogger(__name__)


async def advance_refund(app, ticket):
    """Wake a human interrupt or replay a failed node; never guess completion."""
    agent = app.state.graph
    cfg = {'configurable': {'thread_id': ticket['thread_id']}}
    snapshot = await agent.aget_state(cfg)
    pending = unfinished_nodes(snapshot)
    if pending:
        if pending == {'approval'}:
            if 'approval' not in failed_nodes(snapshot):
                matching = any(
                    isinstance(item.value, dict) and item.value.get('refund_ticket_id') == ticket['id']
                    and item.value.get('order_id') == ticket['order_id']
                    and item.value.get('approval_id') == ticket['approval_id']
                    for task in snapshot.tasks for item in task.interrupts
                )
                if not matching:
                    raise RefundProblem('The approval interrupt does not match the durable ticket.')
            inputs = None if 'approval' in failed_nodes(snapshot) else Command(
                resume={'approved': ticket['action'] == 'approve', 'decided_by': ticket['approver_id']}
            )
        elif pending.issubset({'refund', 'respond'}) and snapshot.values.get('refund_ticket_id') == ticket['id']:
            inputs = None
        else:
            raise RefundProblem('Checkpoint does not match the accepted refund.')
        await agent.ainvoke(inputs, config=cfg)
        snapshot = await agent.aget_state(cfg)
    state = snapshot.values
    decision = 'approved' if ticket['action'] == 'approve' else 'rejected'
    result = state.get('action_result') or {}
    if (unfinished_nodes(snapshot) or state.get('refund_ticket_id') != ticket['id']
            or state.get('approval_decision') != decision or not state.get('final_reply')
            or result.get('order_id') != ticket['order_id']):
        raise RefundProblem('Refund graph is unfinished or has a mismatched outcome.')
    return {'status': 'COMPLETED' if ticket['action'] == 'approve' else 'REJECTED',
            'thread_id': ticket['thread_id'], 'final_reply': state['final_reply']}


async def process_refund_ticket(app, thread_id, *, fast=False):
    settings = app.state.settings
    store = app.state.refunds
    request = Request({'type': 'http', 'app': app, 'headers': []})
    token = uuid.uuid4().hex
    try:
        # No Redis lease surrounds slow graph work. This is the same PostgreSQL
        # graph-writer guard used by chat/retry, so expiry of a job lease cannot
        # let another live worker enter this graph concurrently.
        async with thread_operation(request, thread_id, use_redis=False, hold_db_lock=True):
            ticket = await store.claim(thread_id, token, settings.refund_lease_seconds, fast=fast)
            if ticket is None:
                return
            try:
                async with asyncio.timeout(settings.refund_attempt_timeout):
                    response = await advance_refund(app, ticket)
                    await store.finish(ticket['idempotency_key'], response, token)
            except asyncio.CancelledError:
                # Graceful shutdown makes it immediately recoverable. A hard
                # process crash is recovered after the persisted lease expires.
                await store.release_claim(thread_id, token)
                raise
            except Exception as error:
                logger.exception('Refund attempt failed for thread %s', thread_id)
                failed = await store.fail_attempt(thread_id, token, type(error).__name__,
                                                  settings.refund_max_retries, settings.refund_retry_delay)
                if failed and failed['status'] == 'FAILED':
                    logger.error('Refund requires manual review: thread %s', thread_id)
    except HTTPException as error:
        if error.status_code != 409:
            logger.warning('Refund worker could not acquire capacity for thread %s', thread_id)
    except asyncio.CancelledError:
        raise
    except Exception:
        # If even failure recording is unavailable, keep the durable lease/job;
        # the scanner will find it after the database recovers and lease expires.
        logger.exception('Refund worker interrupted for thread %s', thread_id)


class RefundWorker:
    def __init__(self, app):
        self.app = app
        settings = app.state.settings
        self.capacity = min(settings.refund_worker_concurrency, max(1, settings.pool_max_size // 2))
        self.tasks = {}
        self.sweeper = None
        self.closing = False

    def start(self):
        if self.closing or (self.sweeper is not None and not self.sweeper.done()):
            return
        self.sweeper = asyncio.create_task(self._scan_loop(), name='refund-compensation-sweeper')

    def schedule(self, thread_id, *, fast=False):
        if self.closing or thread_id in self.tasks or len(self.tasks) >= self.capacity:
            return False
        task = asyncio.create_task(process_refund_ticket(self.app, thread_id, fast=fast), name=f'refund:{thread_id}')
        self.tasks[thread_id] = task

        def finished(done):
            if self.tasks.get(thread_id) is done:
                self.tasks.pop(thread_id, None)
            if not done.cancelled():
                error = done.exception()
                if error:
                    logger.error('Unexpected refund task failure: %s', type(error).__name__)
        task.add_done_callback(finished)
        return True

    async def sweep_once(self):
        available = self.capacity - len(self.tasks)
        if self.closing or available <= 0:
            return
        rows = await self.app.state.refunds.find_due(min(available, self.app.state.settings.refund_sweep_batch_size))
        for thread_id in rows:
            self.schedule(thread_id)

    async def _scan_loop(self):
        while True:
            try:
                await self.sweep_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception('Refund compensation scan failed; will retry next interval.')
            await asyncio.sleep(self.app.state.settings.refund_sweep_interval)

    async def join(self):
        """Wait for currently accepted local jobs (also useful to supervised callers)."""
        while self.tasks:
            await asyncio.gather(*list(self.tasks.values()), return_exceptions=True)

    async def close(self):
        self.closing = True
        if self.sweeper is not None:
            self.sweeper.cancel()
            await asyncio.gather(self.sweeper, return_exceptions=True)
        tasks = list(self.tasks.values())
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=self.app.state.settings.shutdown_timeout)
            for task in pending:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
