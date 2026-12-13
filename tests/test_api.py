"""Regression checks for the REST boundary, using isolated SQLite databases."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import asyncio
import gc
import io
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from groq import PermissionDeniedError, RateLimitError
import httpx
from psycopg import OperationalError
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from helppilot import api, config, db, graph, seed


class FakeGraph:
    def __init__(self):
        self.snapshots = {}
        self.stream_events = []
        self.stream_finish = None
        self.stream_error = None
        self.stream_gate = None

    def get_state(self, run_config):
        thread_id = run_config["configurable"]["thread_id"]
        return self.snapshots.get(thread_id, SimpleNamespace(values={}, next=(), tasks=()))

    async def aget_state(self, run_config):
        return self.get_state(run_config)

    async def ainvoke(self, inputs, run_config):
        raise NotImplementedError

    async def astream_events(self, inputs, *, config, version):
        for event in self.stream_events:
            yield event
            if self.stream_gate is not None:
                await self.stream_gate.wait()
        if self.stream_error is not None:
            raise self.stream_error
        if self.stream_finish is not None:
            self.stream_finish(inputs, config)


class APITests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.addCleanup(gc.collect)
        directory = Path(temporary.name)
        self.enterContext(patch.object(config, "DB_PATH", directory / "business.sqlite"))
        self.enterContext(patch.object(config, "CHECKPOINT_DB_PATH", directory / "checkpoints.sqlite"))
        self.enterContext(patch.object(config, "GROQ_API_KEY", "test-key"))
        self.enterContext(patch.dict(os.environ, {"DB_URI": ""}))
        self.graph = FakeGraph()
        self.enterContext(patch.object(graph, "build_graph", return_value=self.graph))
        self.client = self.enterContext(TestClient(api.app))
        with db.get_conn() as connection:
            connection.execute(
                "INSERT INTO customers (id, name, email, created_at) VALUES (?, ?, ?, ?)",
                ("CUST-1001", "Alice", "alice@example.com", db.now()),
            )

    def create_thread(self):
        response = self.client.post("/v1/threads", json={"customer_id": "CUST-1001"})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["thread_id"]

    def pause_for_approval(self, thread_id):
        approval_id = db.record_approval(thread_id, "issue_refund", {"order_id": "ORD-5001", "amount": 129.99})
        self.graph.snapshots[thread_id] = SimpleNamespace(
            values={"messages": [HumanMessage(content="Refund please")]},
            next=("approval",),
            tasks=(SimpleNamespace(interrupts=(SimpleNamespace(value={"approval_id": approval_id}),)),),
        )
        return approval_id

    def complete_approval(self, thread_id, approved, decided_by, app):
        approval = next(item for item in db.get_pending_approvals() if item["thread_id"] == thread_id)
        db.decide_approval(approval["id"], approved, decided_by)
        self.graph.snapshots[thread_id] = SimpleNamespace(
            values={"messages": [AIMessage(content="Decision recorded")], "final_reply": "Decision recorded"},
            next=(),
            tasks=(),
        )

    def test_create_and_read_conversation(self):
        thread_id = self.create_thread()
        response = self.client.get(f"/v1/threads/{thread_id}")
        self.assertEqual(response.json()["status"], "idle")
        self.assertEqual(db.get_thread(thread_id)["customer_id"], "CUST-1001")
        self.assertEqual(self.client.get("/v1/threads/missing").status_code, 404)
        self.assertEqual(self.client.post("/v1/threads", json={"customer_id": "missing"}).status_code, 404)

    def test_failed_task_with_empty_next_is_incomplete_and_blocks_new_messages(self):
        thread_id = self.create_thread()
        self.graph.snapshots[thread_id] = SimpleNamespace(
            values={'messages': [HumanMessage(content='Refund please')]}, next=(),
            tasks=(SimpleNamespace(name='approval', error='RuntimeError: mirror interrupted', interrupts=()),),
        )
        response = self.client.get(f'/v1/threads/{thread_id}')
        self.assertEqual(response.json()['status'], 'incomplete')
        with patch.object(graph, 'arun_turn') as run_turn:
            result = self.client.post(f'/v1/threads/{thread_id}/messages', json={'content': 'hello'})
        self.assertEqual(result.status_code, 409)
        run_turn.assert_not_called()

    def test_invalid_messages_and_approval_types_are_rejected(self):
        thread_id = self.create_thread()
        for body in ({"content": "   "}, {"content": "hello", "customer_id": "CUST-1002"}):
            self.assertEqual(self.client.post(f"/v1/threads/{thread_id}/messages", json=body).status_code, 422)
        self.assertEqual(
            self.client.post("/v1/approvals/1/decision", json={"approved": "false"}).status_code, 422
        )

    def test_week_two_refund_endpoint_requires_postgres(self):
        response = self.client.post('/api/v1/refund/approve',
                                    json={'thread_id': 'missing', 'action': 'approve', 'approver_id': 'staff'},
                                    headers={'X-Idempotency-Key': 'unique-key'})
        self.assertEqual(response.status_code, 503)
        self.assertIn('PostgreSQL', response.json()['detail'])

    def test_message_uses_registered_customer_and_trims_whitespace(self):
        thread_id = self.create_thread()
        with patch.object(graph, "arun_turn") as run_turn:
            response = self.client.post(f"/v1/threads/{thread_id}/messages", json={"content": " hello "})
        self.assertEqual(response.status_code, 200)
        run_turn.assert_awaited_once_with("hello", "CUST-1001", thread_id, app=self.graph)

    def test_pending_conversation_blocks_new_messages(self):
        thread_id = self.create_thread()
        approval_id = self.pause_for_approval(thread_id)
        view = self.client.get(f"/v1/threads/{thread_id}").json()
        self.assertEqual(view["status"], "waiting_approval")
        self.assertEqual(view["pending_approval"]["id"], approval_id)
        with patch.object(graph, "arun_turn") as run_turn:
            response = self.client.post(f"/v1/threads/{thread_id}/messages", json={"content": "hello"})
        self.assertEqual(response.status_code, 409)
        run_turn.assert_not_called()

    def test_duplicate_decision_does_not_resume_twice(self):
        thread_id = self.create_thread()
        approval_id = self.pause_for_approval(thread_id)
        with patch.object(graph, "aresume_turn", side_effect=self.complete_approval) as resume:
            first = self.client.post(f"/v1/approvals/{approval_id}/decision", json={"approved": True})
            duplicate = self.client.post(f"/v1/approvals/{approval_id}/decision", json={"approved": True})
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json()["status"], "completed")
        self.assertEqual(duplicate.status_code, 409)
        self.assertEqual(resume.call_count, 1)

    def test_concurrent_decisions_resume_once(self):
        thread_id = self.create_thread()
        approval_id = self.pause_for_approval(thread_id)
        barrier = threading.Barrier(2)

        def decide():
            barrier.wait(timeout=10)
            return self.client.post(f"/v1/approvals/{approval_id}/decision", json={"approved": True}).status_code

        with patch.object(graph, "aresume_turn", side_effect=self.complete_approval) as resume:
            with ThreadPoolExecutor(max_workers=2) as executor:
                responses = list(executor.map(lambda _: decide(), range(2)))
        self.assertEqual(sorted(responses), [200, 409])
        self.assertEqual(resume.call_count, 1)

    def test_rejection_is_forwarded_and_persisted(self):
        thread_id = self.create_thread()
        approval_id = self.pause_for_approval(thread_id)
        with patch.object(graph, "aresume_turn", side_effect=self.complete_approval) as resume:
            response = self.client.post(
                f"/v1/approvals/{approval_id}/decision", json={"approved": False, "decided_by": "reviewer"}
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(db.get_approval(approval_id)["status"], "rejected")
        resume.assert_awaited_once_with(thread_id, False, decided_by="reviewer", app=self.graph)

    def test_approval_requires_model_configuration_before_side_effects(self):
        thread_id = self.create_thread()
        approval_id = self.pause_for_approval(thread_id)
        with patch.object(config, "GROQ_API_KEY", None), patch.object(graph, "aresume_turn") as resume:
            response = self.client.post(f"/v1/approvals/{approval_id}/decision", json={"approved": True})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(db.get_approval(approval_id)["status"], "pending")
        resume.assert_not_awaited()

    def test_database_error_is_sanitized(self):
        thread_id = self.create_thread()
        with patch.object(graph, "arun_turn", side_effect=OperationalError("private database details")):
            response = self.client.post(f"/v1/threads/{thread_id}/messages", json={"content": "hello"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private", response.text)

    def test_upstream_error_is_reported_without_raw_response(self):
        thread_id = self.create_thread()
        error = PermissionDeniedError(
            "private provider details",
            response=httpx.Response(403, request=httpx.Request("POST", "https://api.groq.com")),
            body={"private": "provider details"},
        )
        with patch.object(graph, "arun_turn", side_effect=error):
            response = self.client.post(f"/v1/threads/{thread_id}/messages", json={"content": "hello"})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["provider_status"], 403)
        self.assertNotIn("private", response.text)

    def test_rate_limit_preserves_status_and_retry_header(self):
        thread_id = self.create_thread()
        error = RateLimitError(
            "rate limited",
            response=httpx.Response(
                429, headers={"retry-after": "3"}, request=httpx.Request("POST", "https://api.groq.com")
            ),
            body={},
        )
        with patch.object(graph, "arun_turn", side_effect=error):
            response = self.client.post(f"/v1/threads/{thread_id}/messages", json={"content": "hello"})
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["retry-after"], "3")

    def test_retry_continues_checkpoint_without_adding_a_message(self):
        thread_id = self.create_thread()
        snapshot = SimpleNamespace(values={"messages": [HumanMessage(content="hello")]}, next=("solver",), tasks=())
        self.graph.snapshots[thread_id] = snapshot
        with patch.object(self.graph, "ainvoke") as invoke:
            response = self.client.post(f"/v1/threads/{thread_id}/retry")
        self.assertEqual(response.status_code, 200)
        invoke.assert_awaited_once_with(None, {"configurable": {"thread_id": thread_id}})
        self.assertEqual(len(response.json()["messages"]), 1)
        snapshot.next = ("approval",)
        with patch.object(self.graph, "ainvoke") as invoke:
            response = self.client.post(f"/v1/threads/{thread_id}/retry")
        self.assertEqual(response.status_code, 409)
        invoke.assert_not_called()

    def test_legacy_thread_schema_is_migrated(self):
        thread_id = self.create_thread()
        with db.get_conn() as connection:
            connection.execute("ALTER TABLE threads DROP COLUMN checkpoint_backend")
        db.init_db()
        self.assertEqual(db.get_thread(thread_id)["checkpoint_backend"], "sqlite")

    def test_conversation_backend_cannot_be_silently_changed(self):
        thread_id = self.create_thread()
        with db.get_conn() as connection:
            connection.execute("UPDATE threads SET checkpoint_backend = 'postgres' WHERE id = ?", (thread_id,))
        response = self.client.get(f"/v1/threads/{thread_id}")
        self.assertEqual(response.status_code, 409)

    def test_sse_filters_internal_models_and_returns_reviewed_result(self):
        self.graph.stream_events = [
            {"event": "on_chat_model_stream", "metadata": {"langgraph_node": node},
             "data": {"chunk": AIMessageChunk(content=text)}}
            for node, text in (("triage", "private classifier"), ("solver", "你好\n"), ("reviewer", "private verdict"))
        ]

        def finish(inputs, run_config):
            thread_id = run_config["configurable"]["thread_id"]
            self.graph.snapshots[thread_id] = SimpleNamespace(
                values={"messages": inputs["messages"] + [AIMessage(content="Reviewed reply")],
                        "final_reply": "Reviewed reply"}, next=(), tasks=(),
            )

        self.graph.stream_finish = finish
        response = self.client.post("/api/v1/chat/stream", json={"thread_id": "stream-1", "message": "你好"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.headers["content-type"])
        self.assertEqual(response.headers["x-accel-buffering"], "no")
        self.assertNotIn("private classifier", response.text)
        self.assertNotIn("private verdict", response.text)
        frames = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
        self.assertEqual(frames[-1], "[DONE]")
        payloads = [json.loads(frame) for frame in frames[:-1]]
        token = next(payload for payload in payloads if payload["type"] == "token")
        self.assertEqual(token["content"], "你好\n")
        self.assertTrue(token["draft"])
        self.assertEqual(payloads[-1]["reply"], "Reviewed reply")

    def test_sse_reports_pending_approval_and_done(self):
        def finish(inputs, run_config):
            self.pause_for_approval(run_config["configurable"]["thread_id"])

        self.graph.stream_finish = finish
        response = self.client.post("/api/v1/chat/stream", json={"thread_id": "stream-refund", "message": "Refund please"})
        frames = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
        payload = json.loads(frames[0])
        self.assertEqual(payload["type"], "interrupt")
        self.assertEqual(payload["status"], "pending_approval")
        self.assertEqual(payload["thread_id"], "stream-refund")
        self.assertEqual(frames[-1], "[DONE]")
        self.assertEqual(self.client.get("/api/v1/threads/stream-refund").json()["status"], "waiting_approval")

    def test_sse_error_frame_keeps_provider_status(self):
        self.graph.stream_error = RateLimitError(
            "rate limited", response=httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com")), body={}
        )
        response = self.client.post("/api/v1/chat/stream", json={"thread_id": "stream-error", "message": "hello"})
        frame = next(line[6:] for line in response.text.splitlines() if line.startswith("data: "))
        self.assertEqual(json.loads(frame)["status"], 429)
        self.assertTrue(response.text.rstrip().endswith("data: [DONE]"))

    def test_sse_preflight_failure_releases_conversation_lock(self):
        response = self.client.post(
            "/api/v1/chat/stream", json={"thread_id": "stream-preflight", "message": "hello", "customer_id": "missing"}
        )
        self.assertEqual(response.status_code, 404)
        response = self.client.post("/api/v1/chat/stream", json={"thread_id": "stream-preflight", "message": "hello"})
        self.assertEqual(response.status_code, 200)

    def test_seed_can_reset_customers_after_conversations_exist(self):
        self.create_thread()
        with redirect_stdout(io.StringIO()):
            seed.seed_sqlite()
        with db.get_conn() as connection:
            count = connection.execute("SELECT COUNT(*) FROM threads").fetchone()[0]
        self.assertEqual(count, 0)


class StreamingLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.addCleanup(gc.collect)
        directory = Path(temporary.name)
        self.enterContext(patch.object(config, "DB_PATH", directory / "business.sqlite"))
        self.enterContext(patch.object(config, "CHECKPOINT_DB_PATH", directory / "checkpoints.sqlite"))
        self.enterContext(patch.object(config, "GROQ_API_KEY", "test-key"))
        self.enterContext(patch.dict(os.environ, {"DB_URI": ""}))
        self.graph = FakeGraph()
        self.enterContext(patch.object(graph, "build_graph", return_value=self.graph))
        await self.enterAsyncContext(api.lifespan(api.app))
        with db.get_conn() as connection:
            connection.execute(
                "INSERT INTO customers (id, name, email, created_at) VALUES (?, ?, ?, ?)",
                ("CUST-1001", "Alice", "alice@example.com", db.now()),
            )

    async def test_disconnect_keeps_run_tracked_until_checkpoint_finishes(self):
        self.graph.stream_events = [{
            "event": "on_chat_model_stream", "metadata": {"langgraph_node": "solver"},
            "data": {"chunk": AIMessageChunk(content="hello")},
        }]
        self.graph.stream_gate = asyncio.Event()

        def finish(inputs, run_config):
            self.graph.snapshots["disconnect"] = SimpleNamespace(
                values={"messages": inputs["messages"] + [AIMessage(content="hello")], "final_reply": "hello"},
                next=(), tasks=(),
            )

        self.graph.stream_finish = finish
        request = Request({"type": "http", "app": api.app, "headers": []})
        body = api.ChatStreamRequest(thread_id="disconnect", message="hello")
        response = await api.chat_stream(body, request)
        first = await anext(response.body_iterator)
        self.assertIn('"type": "token"', first)
        with self.assertRaises(HTTPException) as conflict:
            await api.chat_stream(body, request)
        self.assertEqual(conflict.exception.status_code, 409)
        self.assertEqual((await api.get_thread("disconnect", request)).status, "running")
        health = json.loads((await api.health(request)).body)
        self.assertEqual(health['dependencies']['checkpoints'], 'ok')
        await response.body_iterator.aclose()
        tasks = list(api.app.state.stream_tasks)
        self.assertEqual(len(tasks), 1)
        self.graph.stream_gate.set()
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
        result = await api.get_thread("disconnect", request)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.reply, "hello")


if __name__ == "__main__":
    unittest.main()
