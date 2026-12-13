"""Opt-in checks against a real PostgreSQL instance, without external LLM calls."""
import asyncio
from contextlib import redirect_stdout
import gc
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import uuid

from langchain_core.messages import AIMessage

from app.agent.graph import build_graph
from app.core.config import BackendSettings
from app.core.persistence import open_checkpointer
from helppilot import config, db, graph, seed


class RefundModel:
    def __init__(self, model):
        self.model = model
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if self.model == config.TRIAGE_MODEL:
            return AIMessage(content='{"route": "use_tools", "reason": "refund requested"}')
        self.calls += 1
        if self.calls == 1:
            return AIMessage(content="", tool_calls=[{
                "id": "draft-call", "type": "tool_call", "name": "create_refund_draft",
                "args": {"order_id": "ORD-5001", "amount": 129.99},
            }])
        return AIMessage(content="A specialist will review your refund request.")


@unittest.skipUnless(os.getenv("TEST_POSTGRES_URI"), "Set TEST_POSTGRES_URI for PostgreSQL integration tests.")
class PostgresPersistenceTests(unittest.TestCase):
    def run_refund_case(self, approved):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(config, "DB_PATH", Path(directory) / "business.sqlite"):
                with redirect_stdout(io.StringIO()):
                    seed.seed_sqlite()
                try:
                    with patch.object(graph, "_llm", side_effect=RefundModel):
                        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
                            runner.run(self.verify_restart(approved))
                finally:
                    gc.collect()

    async def verify_restart(self, approved):
        settings = BackendSettings(db_uri=os.environ["TEST_POSTGRES_URI"], pool_max_size=2, pool_timeout=10)
        thread_id = f"pg-test-{uuid.uuid4().hex}"
        async with open_checkpointer(settings) as (checkpointer, pool):
            agent = build_graph(checkpointer)
            result = await graph.arun_turn("Refund ORD-5001 please", "CUST-1001", thread_id, app=agent)
            self.assertEqual(result["status"], "interrupted")
            approval_id = result["interrupt"]["approval_id"]
            async with pool.connection() as connection:
                cursor = await connection.execute(
                    "SELECT COUNT(*) AS count FROM checkpoints WHERE thread_id = %s", (thread_id,)
                )
                self.assertGreater((await cursor.fetchone())["count"], 0)
            with db.get_conn() as connection:
                self.assertEqual(connection.execute(
                    "SELECT COUNT(*) FROM actions_log WHERE thread_id = ? AND action = 'issue_refund'", (thread_id,)
                ).fetchone()[0], 0)
        self.assertTrue(pool.closed)

        async with open_checkpointer(settings) as (checkpointer, pool):
            agent = build_graph(checkpointer)
            snapshot = await agent.aget_state({"configurable": {"thread_id": thread_id}})
            self.assertEqual(snapshot.values["messages"][0].content, "Refund ORD-5001 please")
            self.assertEqual(snapshot.tasks[0].interrupts[0].value["approval_id"], approval_id)
            result = await graph.aresume_turn(thread_id, approved, decided_by="postgres-test", app=agent)
            self.assertEqual(result["status"], "done")
            self.assertTrue(result["state"]["final_reply"])
            self.assertEqual(db.get_approval(approval_id)["status"], "approved" if approved else "rejected")
            with db.get_conn() as connection:
                count = connection.execute(
                    "SELECT COUNT(*) FROM actions_log WHERE thread_id = ? AND action = 'issue_refund'", (thread_id,)
                ).fetchone()[0]
            self.assertEqual(count, 1 if approved else 0)
        self.assertTrue(pool.closed)

    def test_approval_survives_pool_and_graph_restart(self):
        self.run_refund_case(True)

    def test_rejection_survives_pool_and_graph_restart(self):
        self.run_refund_case(False)


if __name__ == "__main__":
    unittest.main()
