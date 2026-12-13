"""Short synchronous acceptance; execution is a durable background job."""
import hashlib
import logging
from typing import Annotated, Literal
from urllib.parse import quote

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from redis.exceptions import RedisError

from app.core.redis_lock import AsyncRedisLock
from app.core.graph_state import unfinished_nodes
from app.core.refunds import RefundProblem, request_hash

logger = logging.getLogger(__name__)
router = APIRouter(prefix='/api/v1/refund', tags=['Refund'])


class ApproveRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    thread_id: str = Field(min_length=1, max_length=64)
    action: Literal['approve', 'reject']
    approver_id: str = Field(min_length=1, max_length=64)
    reason: str = Field(default='', max_length=2000)


class ApproveResponse(BaseModel):
    status: Literal['PROCESSING', 'COMPLETED', 'REJECTED', 'FAILED']
    thread_id: str
    final_reply: str | None = None
    message: str | None = None


class RefundStatusResponse(BaseModel):
    thread_id: str
    status: Literal['PENDING', 'PROCESSING', 'COMPLETED', 'REJECTED', 'FAILED']
    action: Literal['approve', 'reject'] | None
    retry_count: int
    last_error: str | None
    manual_review_required: bool
    final_reply: str | None


def matching_interrupt(snapshot, ticket):
    return any(
        isinstance(item.value, dict)
        and item.value.get('refund_ticket_id') == ticket['id']
        and item.value.get('order_id') == ticket['order_id']
        and item.value.get('approval_id') == ticket['approval_id']
        for task in snapshot.tasks for item in task.interrupts
    )


def validate_replay(existing, fingerprint):
    if existing and existing['request_hash'] != fingerprint:
        raise RefundProblem('This idempotency key is bound to a different request.')


async def process_approval(body, request, key):
    store = request.app.state.refunds
    if store is None:
        raise RefundProblem('Refund approval requires DB_URI (PostgreSQL) and Redis.', 503)
    fingerprint = request_hash(body.thread_id, body.action, body.approver_id, body.reason)
    digest = hashlib.sha256(body.thread_id.encode()).hexdigest()
    lock = AsyncRedisLock(request.app.state.redis, f'lock:refund:accept:{digest}', expire_seconds=5)
    try:
        acquired = await lock.acquire()
    except RedisError:
        # A committed request may still be queried/replayed when Redis is down.
        # Never create a new decision without the short acceptance guard.
        existing = await store.get_request(key)
        validate_replay(existing, fingerprint)
        if existing:
            return existing['response'] if existing['state'] != 'PROCESSING' else accepted(body.thread_id)
        raise
    if not acquired:
        raise HTTPException(409, 'This refund decision is being accepted by another request.')
    try:
        existing = await store.get_request(key)
        validate_replay(existing, fingerprint)
        if existing:
            return existing['response'] if existing['state'] != 'PROCESSING' else accepted(body.thread_id)
        ticket = await store.get_ticket(body.thread_id)
        if ticket is None:
            raise RefundProblem('Refund ticket not found.', 404)
        if ticket['status'] != 'PENDING':
            raise RefundProblem('This refund already has a decision; retry the original key.')
        # Serialize read-only checkpoint validation for this ticket too. This is
        # database I/O only; no graph execution or provider call occurs here.
        snapshot = await request.app.state.graph.aget_state({'configurable': {'thread_id': body.thread_id}})
        if 'approval' not in unfinished_nodes(snapshot) or not matching_interrupt(snapshot, ticket):
            raise RefundProblem('The conversation is not waiting for this refund approval.')
        await store.decide(ticket, key, fingerprint, body.action, body.approver_id, body.reason,
                           recovery_delay=request.app.state.settings.refund_recovery_delay)
        return accepted(body.thread_id)
    finally:
        try:
            await lock.release()
        except RedisError:
            logger.warning('Refund acceptance lease release failed; it will expire.')


def accepted(thread_id):
    return {'status': 'PROCESSING', 'thread_id': thread_id, 'final_reply': None,
            'message': 'Decision accepted; processing asynchronously.'}


@router.post('/approve', response_model=ApproveResponse, status_code=202,
             responses={200: {'model': ApproveResponse, 'description': 'Saved terminal result'}})
async def approve_refund(
    body: ApproveRequest, request: Request,
    x_idempotency_key: Annotated[str, Header(min_length=1, max_length=64, pattern=r'^\S+$')],
):
    try:
        result = await process_approval(body, request, x_idempotency_key)
    except (RefundProblem, HTTPException):
        raise
    except Exception:
        logger.exception('Refund acceptance interrupted for thread %s', body.thread_id)
        raise HTTPException(503, 'Acceptance could not be confirmed. Retry the identical request with the same idempotency key.') from None
    if result['status'] == 'PROCESSING':
        try:
            request.app.state.refund_worker.schedule(body.thread_id, fast=True)
        except Exception:
            # The committed row is the queue. Losing this hint must not undo 202.
            logger.exception('Fast-path scheduling failed; compensation will recover thread %s', body.thread_id)
        return JSONResponse(status_code=202, content=result,
                            headers={'Location': f'/api/v1/refund/{quote(body.thread_id, safe="")}', 'Retry-After': '2'})
    return JSONResponse(status_code=200, content=result)


@router.get('/{thread_id}', response_model=RefundStatusResponse)
async def refund_status(thread_id: str, request: Request):
    store = request.app.state.refunds
    if store is None:
        raise RefundProblem('Refund status requires PostgreSQL.', 503)
    ticket = await store.get_ticket(thread_id)
    if ticket is None:
        raise RefundProblem('Refund ticket not found.', 404)
    record = await store.get_request(ticket['idempotency_key']) if ticket['idempotency_key'] else None
    result = record['response'] if record and record['response'] else {}
    return {'thread_id': thread_id, 'status': ticket['status'], 'action': ticket['action'],
            'retry_count': ticket['retry_count'], 'last_error': ticket['last_error'],
            'manual_review_required': ticket['status'] == 'FAILED', 'final_reply': result.get('final_reply')}
