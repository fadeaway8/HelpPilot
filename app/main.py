"""FastAPI entry point, lifespan resources, REST routes and SSE streaming."""
from __future__ import annotations

# Load .env before importing model integrations.
from app.core.config import BackendSettings

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import sqlite3
from typing import Any, Literal
import uuid
from weakref import WeakValueDictionary

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from groq import APIConnectionError, APIStatusError, RateLimitError
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from psycopg import Error as DatabaseError
from psycopg_pool import PoolTimeout
from redis.asyncio import Redis
from redis.exceptions import RedisError
from starlette.concurrency import run_in_threadpool

from app.agent.graph import build_graph
from app.core.business import BusinessStore
from app.core.mcp import router as mcp_router
from app.core.persistence import open_checkpointer
from app.core.graph_state import unfinished_nodes
from app.core.operations import acquire_thread, thread_operation
from app.core.monitoring import RequestTimingMiddleware, readiness, render_metrics
from app.core.refunds import RefundProblem, RefundStore
from app.api.refund import ApproveRequest, ApproveResponse, approve_refund, router as refund_router
from app.services.refund_worker import RefundWorker
from app.rag.config import RAGSettings
from app.rag.schema import ensure_schema, validate_index
from app.rag.retriever import PostgresRetriever
from helppilot import config, db, graph

logger = logging.getLogger(__name__)


class APIRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class CreateThreadRequest(APIRequest):
    customer_id: str = Field(min_length=1, examples=["CUST-1001"])


class SendMessageRequest(APIRequest):
    content: str = Field(min_length=1, examples=["My package never arrived, order ORD-5001. I want a refund."])


class ChatStreamRequest(APIRequest):
    thread_id: str = Field(min_length=1, max_length=64, examples=["user_001"])
    message: str = Field(min_length=1)
    customer_id: str = Field(default="CUST-1001", min_length=1)


class ApprovalDecisionRequest(APIRequest):
    approved: StrictBool
    decided_by: str = Field(default="staff", min_length=1, max_length=64)


class CustomerResponse(BaseModel):
    id: str
    name: str


class MessageResponse(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ApprovalResponse(BaseModel):
    id: int
    thread_id: str
    action: str
    payload: dict[str, Any]
    status: Literal["pending", "approved", "rejected"] = "pending"
    created_at: str


class ThreadResponse(BaseModel):
    thread_id: str
    customer_id: str
    status: Literal["idle", "running", "waiting_approval", "completed", "incomplete", "processing_refund", "refund_failed"]
    messages: list[MessageResponse]
    reply: str | None
    citations: list[str]
    pending_approval: ApprovalResponse | None


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = BackendSettings()
    async with open_checkpointer(settings) as (checkpointer, pool):
        app.state.settings = settings
        app.state.checkpointer = checkpointer
        app.state.pool = pool
        if pool is not None:
            app.state.business = BusinessStore(pool)
            await app.state.business.setup()
            if await app.state.business.is_empty():
                await app.state.business.seed_defaults()
        else:
            app.state.business = None
            await run_in_threadpool(db.init_db)
        app.state.refunds = RefundStore(pool) if pool is not None else None
        if app.state.refunds is not None:
            await app.state.refunds.setup()
        app.state.redis = Redis.from_url(settings.redis_url, socket_connect_timeout=3, socket_timeout=3)
        rag_settings = RAGSettings()
        app.state.retriever = None
        if settings.mock_llm:
            logger.warning('MOCK_LLM enabled: deterministic model nodes; retrieval disabled. Infrastructure benchmark only.')
            app.state.graph = build_graph(
                checkpointer, app.state.refunds, mock_settings=settings, business_store=app.state.business
            )
        elif rag_settings.use_postgres(pool):
            await ensure_schema(pool, rag_settings)
            await validate_index(pool, rag_settings, allow_empty=True)
            app.state.retriever = PostgresRetriever(pool, rag_settings)
            app.state.graph = build_graph(
                checkpointer, app.state.refunds, app.state.retriever, business_store=app.state.business
            )
        else:
            app.state.graph = build_graph(
                checkpointer, app.state.refunds, business_store=app.state.business
            ) if pool is not None else build_graph(checkpointer)
        app.state.thread_locks = WeakValueDictionary()
        # Reserve capacity for checkpoint/store calls while writer guards hold a
        # connection. This prevents many unrelated threads exhausting the pool.
        app.state.writer_slots = asyncio.Semaphore(max(1, settings.pool_max_size // 2))
        app.state.stream_tasks = set()
        app.state.refund_worker = RefundWorker(app) if pool is not None else None
        if app.state.refund_worker is not None:
            app.state.refund_worker.start()
        try:
            yield
        finally:
            if app.state.refund_worker is not None:
                await app.state.refund_worker.close()
            tasks = list(app.state.stream_tasks)
            if tasks:
                _, pending = await asyncio.wait(tasks, timeout=settings.shutdown_timeout)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            await app.state.redis.aclose()


app = FastAPI(
    title="HelpPilot Backend",
    version="0.4.0",
    description="Async conversations, streamed drafts and human approval of simulated refunds.",
    lifespan=lifespan,
)
router = APIRouter(prefix="/v1")
app.add_middleware(RequestTimingMiddleware)


def provider_problem(error):
    headers = {}
    if isinstance(error, RateLimitError):
        status = 429
        detail = "Model provider rate limit reached. Retry this run later."
        if retry_after := error.response.headers.get("retry-after"):
            headers["Retry-After"] = retry_after
    elif isinstance(error, APIConnectionError):
        status = 503
        detail = "Model provider is unavailable. Retry this run later."
    else:
        status = 502
        detail = "Model provider rejected the request."
    body = {"detail": detail}
    if isinstance(error, APIStatusError):
        body["provider_status"] = error.status_code
    return status, body, headers


@app.exception_handler(APIConnectionError)
@app.exception_handler(APIStatusError)
async def model_error(request: Request, error):
    status, body, headers = provider_problem(error)
    return JSONResponse(status_code=status, content=body, headers=headers)


@app.exception_handler(DatabaseError)
@app.exception_handler(PoolTimeout)
@app.exception_handler(sqlite3.Error)
async def database_error(request: Request, error):
    return JSONResponse(status_code=503, content={"detail": "Database is unavailable. Inspect the run before retrying."})


@app.exception_handler(RefundProblem)
async def refund_problem(request: Request, error):
    return JSONResponse(status_code=error.status_code, content={'detail': error.detail})


@app.exception_handler(RedisError)
async def redis_problem(request: Request, error):
    return JSONResponse(status_code=503, content={'detail': 'Redis is unavailable. Retry later with the same request key.'})


async def thread_response(request: Request, thread_id: str) -> ThreadResponse:
    business = getattr(request.app.state, 'business', None)
    record = await (business.get_thread(thread_id) if business is not None else run_in_threadpool(db.get_thread, thread_id))
    if record is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    backend = request.app.state.settings.checkpoint_backend
    if record["checkpoint_backend"] != backend:
        raise HTTPException(status_code=409, detail="Use this conversation's original checkpoint backend or a new thread ID.")
    snapshot = await request.app.state.graph.aget_state({"configurable": {"thread_id": thread_id}})
    state = snapshot.values
    approval_ids = {
        item.value.get("approval_id")
        for task in snapshot.tasks
        for item in task.interrupts
        if isinstance(item.value, dict)
    }
    approvals = await (
        business.get_pending_approvals(backend)
        if business is not None
        else run_in_threadpool(db.get_pending_approvals, backend)
    )
    pending = next(
        (item for item in approvals if item["thread_id"] == thread_id and item["id"] in approval_ids), None
    )
    status = "idle"
    ticket = await request.app.state.refunds.get_ticket(thread_id) if request.app.state.refunds is not None else None
    if ticket and ticket['status'] in ('PROCESSING', 'FAILED'):
        status = 'processing_refund' if ticket['status'] == 'PROCESSING' else 'refund_failed'
        pending = None
    elif pending is not None:
        status = "waiting_approval"
    elif unfinished_nodes(snapshot):
        status = "incomplete"
    elif state.get("messages"):
        status = "completed"
    messages = [
        MessageResponse(
            role="user" if isinstance(message, HumanMessage) else "assistant",
            content=message.content if isinstance(message.content, str) else json.dumps(message.content, ensure_ascii=False),
        )
        for message in state.get("messages", [])
        if isinstance(message, (HumanMessage, AIMessage))
    ]
    return ThreadResponse(
        thread_id=thread_id, customer_id=record["customer_id"], status=status,
        messages=messages, reply=state.get("final_reply") or None,
        citations=state.get("citations", []),
        pending_approval=ApprovalResponse(**pending) if pending is not None else None,
    )


async def prepare_turn(request: Request, thread_id: str):
    current = await thread_response(request, thread_id)
    if request.app.state.refunds is not None and await request.app.state.refunds.has_unfinished(thread_id):
        raise HTTPException(409, 'The accepted refund is processing or requires manual review. Inspect its refund status first.')
    if current.status in ("waiting_approval", "incomplete", "processing_refund", "refund_failed"):
        raise HTTPException(status_code=409, detail="Complete the current run before sending another message.")
    if not request.app.state.settings.mock_llm and not config.GROQ_API_KEY:
        raise HTTPException(status_code=503, detail="Configure GROQ_API_KEY before sending messages.")
    return current


@app.get('/live', tags=['System'])
async def live():
    return {'status': 'alive'}


@app.get("/health", tags=['System'])
async def health(request: Request):
    return await readiness(request)


@app.get("/metrics", tags=['System'])
async def metrics_endpoint(request: Request):
    return render_metrics(request)


@router.get("/customers", response_model=list[CustomerResponse])
async def customers(request: Request):
    business = getattr(request.app.state, 'business', None)
    if business is not None:
        return await business.list_customers()
    def _list():
        with db.get_conn() as connection:
            rows = connection.execute("SELECT id, name FROM customers ORDER BY id").fetchall()
        return [dict(row) for row in rows]
    return await run_in_threadpool(_list)


@router.get("/customers/{customer_id}/memory")
async def customer_memory(customer_id: str, request: Request):
    business = getattr(request.app.state, 'business', None)
    if business is not None:
        if await business.get_customer(customer_id) is None:
            raise HTTPException(status_code=404, detail="Customer not found.")
        facts = await business.get_stored_facts(customer_id)
    else:
        if await run_in_threadpool(db.get_customer, customer_id) is None:
            raise HTTPException(status_code=404, detail="Customer not found.")
        facts = await run_in_threadpool(db.get_stored_facts, customer_id)
    return {"customer_id": customer_id, "facts": facts}


@router.post("/threads", response_model=ThreadResponse, status_code=201)
async def create_thread(body: CreateThreadRequest, request: Request):
    business = getattr(request.app.state, 'business', None)
    cust = await (business.get_customer(body.customer_id) if business is not None else run_in_threadpool(db.get_customer, body.customer_id))
    if cust is None:
        raise HTTPException(status_code=404, detail="Customer not found.")
    thread_id = f"api-{uuid.uuid4().hex}"
    if business is not None:
        await business.create_thread(thread_id, body.customer_id, request.app.state.settings.checkpoint_backend)
    else:
        await run_in_threadpool(db.create_thread, thread_id, body.customer_id, request.app.state.settings.checkpoint_backend)
    return await thread_response(request, thread_id)


@router.get("/threads/{thread_id}", response_model=ThreadResponse)
async def get_thread(thread_id: str, request: Request):
    response = await thread_response(request, thread_id)
    lock = request.app.state.thread_locks.get(thread_id)
    if lock is not None and lock.locked() and response.status not in ('processing_refund', 'refund_failed'):
        response.status = "running"
    return response


@router.post("/threads/{thread_id}/messages", response_model=ThreadResponse)
async def send_message(thread_id: str, body: SendMessageRequest, request: Request):
    async with thread_operation(request, thread_id):
        current = await prepare_turn(request, thread_id)
        await graph.arun_turn(body.content, current.customer_id, thread_id, app=request.app.state.graph)
        return await thread_response(request, thread_id)


@router.post("/threads/{thread_id}/retry", response_model=ThreadResponse)
async def retry_run(thread_id: str, request: Request):
    async with thread_operation(request, thread_id):
        current = await thread_response(request, thread_id)
        snapshot = await request.app.state.graph.aget_state({"configurable": {"thread_id": thread_id}})
        pending = unfinished_nodes(snapshot)
        if request.app.state.refunds is not None and pending == {'approval'}:
            ticket = await request.app.state.refunds.get_ticket(thread_id)
            interrupted = any(task.interrupts for task in snapshot.tasks)
            if not interrupted and (ticket is None or ticket['status'] == 'PENDING'):
                # A crash while creating the ticket, before interrupt was saved.
                # Creation is idempotent; this reaches the human gate, not payment.
                await request.app.state.graph.ainvoke(None, {'configurable': {'thread_id': thread_id}})
                return await thread_response(request, thread_id)
        if current.status != "incomplete" or not pending or not pending.issubset({"triage", "solver", "reviewer"}):
            raise HTTPException(status_code=409, detail="This run is not paused at a retryable model node.")
        if not request.app.state.settings.mock_llm and not config.GROQ_API_KEY:
            raise HTTPException(status_code=503, detail="Configure GROQ_API_KEY before retrying.")
        await request.app.state.graph.ainvoke(None, {"configurable": {"thread_id": thread_id}})
        return await thread_response(request, thread_id)


@router.get("/approvals", response_model=list[ApprovalResponse])
async def pending_approvals(request: Request):
    business = getattr(request.app.state, 'business', None)
    backend = request.app.state.settings.checkpoint_backend
    items = await (
        business.get_pending_approvals(backend)
        if business is not None
        else run_in_threadpool(db.get_pending_approvals, backend)
    )
    result = []
    for item in items:
        if request.app.state.refunds is not None:
            ticket = await request.app.state.refunds.get_ticket(item['thread_id'])
            if ticket and ticket['status'] != 'PENDING':
                continue
        thread_rec = await (
            business.get_thread(item["thread_id"])
            if business is not None
            else run_in_threadpool(db.get_thread, item["thread_id"])
        )
        if thread_rec is not None:
            result.append(ApprovalResponse(**item))
    return result


@router.post("/approvals/{approval_id}/decision", response_model=ThreadResponse | ApproveResponse,
             responses={202: {'model': ApproveResponse, 'description': 'Durably accepted refund decision'}})
async def decide_approval(approval_id: int, body: ApprovalDecisionRequest, request: Request):
    business = getattr(request.app.state, 'business', None)
    approval = await (
        business.get_approval(approval_id)
        if business is not None
        else run_in_threadpool(db.get_approval, approval_id)
    )
    if approval is None:
        raise HTTPException(status_code=404, detail="Approval not found.")
    if request.app.state.refunds is not None:
        # Keep both historical paths behind the same distributed guards. A stable
        # key gives legacy callers crash recovery without changing their payload.
        ticket = await request.app.state.refunds.get_ticket(approval['thread_id'])
        if ticket is None or ticket['approval_id'] != approval_id:
            raise HTTPException(409, 'This approval predates the refund backend; finish it with the original backend.')
        return await approve_refund(
            ApproveRequest(thread_id=approval['thread_id'], action='approve' if body.approved else 'reject',
                           approver_id=body.decided_by), request, f'legacy-approval-{approval_id}',
        )
    async with thread_operation(request, approval["thread_id"]):
        approval = await (
            business.get_approval(approval_id)
            if business is not None
            else run_in_threadpool(db.get_approval, approval_id)
        )
        if approval["status"] != "pending":
            raise HTTPException(status_code=409, detail="This approval has already been decided.")
        current = await thread_response(request, approval["thread_id"])
        if current.status != "waiting_approval" or current.pending_approval.id != approval_id:
            raise HTTPException(status_code=409, detail="The conversation is not waiting for this approval.")
        if not request.app.state.settings.mock_llm and not config.GROQ_API_KEY:
            raise HTTPException(status_code=503, detail="Configure GROQ_API_KEY before completing approval.")
        await graph.aresume_turn(
            approval["thread_id"], body.approved, decided_by=body.decided_by, app=request.app.state.graph
        )
        return await thread_response(request, approval["thread_id"])


@app.post("/api/v1/chat/stream", response_class=StreamingResponse)
async def chat_stream(body: ChatStreamRequest, request: Request):
    lock = await acquire_thread(request, body.thread_id)
    try:
        business = getattr(request.app.state, 'business', None)
        record = await (
            business.get_thread(body.thread_id)
            if business is not None
            else run_in_threadpool(db.get_thread, body.thread_id)
        )
        if record is None:
            cust = await (
                business.get_customer(body.customer_id)
                if business is not None
                else run_in_threadpool(db.get_customer, body.customer_id)
            )
            if cust is None:
                raise HTTPException(status_code=404, detail="Customer not found.")
            snapshot = await request.app.state.graph.aget_state({"configurable": {"thread_id": body.thread_id}})
            if snapshot.values:
                raise HTTPException(status_code=409, detail="This thread ID already exists in the checkpoint store.")
            if business is not None:
                await business.create_thread(body.thread_id, body.customer_id, request.app.state.settings.checkpoint_backend)
            else:
                await run_in_threadpool(
                    db.create_thread, body.thread_id, body.customer_id, request.app.state.settings.checkpoint_backend
                )
        elif record["customer_id"] != body.customer_id:
            raise HTTPException(status_code=409, detail="This conversation belongs to another customer.")
        current = await prepare_turn(request, body.thread_id)
    except BaseException:
        await lock.release()
        raise

    queue = asyncio.Queue()
    disconnected = asyncio.Event()

    def emit(payload):
        if not disconnected.is_set():
            queue.put_nowait(payload)

    async def produce():
        try:
            inputs = graph._fresh_turn_state(body.message, current.customer_id, body.thread_id)
            run_config = {"configurable": {"thread_id": body.thread_id}}
            async for event in request.app.state.graph.astream_events(inputs, config=run_config, version="v2"):
                if event["event"] == "on_chat_model_stream" and event.get("metadata", {}).get("langgraph_node") == "solver":
                    content = event["data"]["chunk"].content
                    if isinstance(content, list):
                        content = "".join(block.get("text", "") for block in content if isinstance(block, dict))
                    if content:
                        emit({"type": "token", "content": content, "draft": True, "thread_id": body.thread_id})
                elif event["event"] == "on_chain_start" and event.get("name") in {
                    "triage", "solver", "approval", "reviewer", "respond"
                }:
                    emit({"type": "node", "node": event["name"], "thread_id": body.thread_id})
            final = await thread_response(request, body.thread_id)
            if final.status == "waiting_approval":
                emit({
                    "type": "interrupt", "status": "pending_approval", "thread_id": body.thread_id,
                    "approval": final.pending_approval.model_dump(),
                })
            else:
                emit({"type": "result", **final.model_dump()})
        except (APIConnectionError, APIStatusError) as error:
            status, problem, headers = provider_problem(error)
            emit({
                "type": "error", "status": status, "thread_id": body.thread_id,
                **problem, "retry_after": headers.get("Retry-After"),
            })
        except (DatabaseError, PoolTimeout, sqlite3.Error):
            emit({"type": "error", "status": 503, "detail": "Database is unavailable. Inspect the run before retrying."})
        except Exception:
            logger.exception("Streaming run failed for thread %s", body.thread_id)
            emit({"type": "error", "status": 500, "detail": "Run failed. Inspect the conversation before retrying."})
        finally:
            emit("[DONE]")
            emit(None)
            await lock.release()

    task = asyncio.create_task(produce())
    request.app.state.stream_tasks.add(task)
    task.add_done_callback(request.app.state.stream_tasks.discard)

    async def consume():
        try:
            while True:
                try:
                    payload = await asyncio.wait_for(queue.get(), timeout=15)
                except TimeoutError:
                    yield ": ping\n\n"
                    continue
                if payload is None:
                    break
                data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
                yield f"data: {data}\n\n"
        finally:
            disconnected.set()

    return StreamingResponse(
        consume(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


app.include_router(router, include_in_schema=False)
app.include_router(router, prefix="/api")
app.include_router(refund_router)
app.include_router(mcp_router)
