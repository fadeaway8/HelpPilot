"""SQLite schema + tiny data-access helpers.

One physical database (config.DB_PATH) holds all the *business* data the agent
reasons over and writes to: customers, their tickets, per-customer stored facts
(a crude long-term memory), orders, plus two audit-style tables the agent writes
during a run — actions_log (everything it did) and approvals (the human gate for
sensitive actions). LangGraph's own durable checkpoint state lives in a separate
file (config.CHECKPOINT_DB_PATH) and is managed by the checkpointer, not here.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    email       TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS threads (
    id          TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
    checkpoint_backend TEXT NOT NULL DEFAULT 'sqlite',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tickets (
    id          TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(id),
    subject     TEXT NOT NULL,
    status      TEXT NOT NULL,        -- open | resolved | escalated
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stored_facts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT NOT NULL REFERENCES customers(id),
    fact        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    id              TEXT PRIMARY KEY,
    customer_id     TEXT NOT NULL REFERENCES customers(id),
    item            TEXT NOT NULL,
    amount          REAL NOT NULL,
    status          TEXT NOT NULL,    -- delivered | in_transit | lost | processing
    carrier         TEXT,
    tracking_number TEXT,
    last_scan       TEXT,             -- human-readable last carrier scan
    created_at      TEXT NOT NULL
);

-- Audit trail: every tool action the agent takes is appended here.
CREATE TABLE IF NOT EXISTS actions_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   TEXT,
    customer_id TEXT,
    action      TEXT NOT NULL,
    payload     TEXT,                 -- JSON
    result      TEXT,                 -- JSON
    created_at  TEXT NOT NULL
);

-- Human-in-the-loop gate for sensitive actions (e.g. issue_refund).
CREATE TABLE IF NOT EXISTS approvals (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   TEXT NOT NULL,
    action      TEXT NOT NULL,
    payload     TEXT,                 -- JSON
    status      TEXT NOT NULL,        -- pending | approved | rejected
    decided_by  TEXT,
    created_at  TEXT NOT NULL,
    decided_at  TEXT
);

-- Final replies the agent sends, persisted by the respond node.
CREATE TABLE IF NOT EXISTS responses (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   TEXT NOT NULL,
    customer_id TEXT,
    ticket_id   TEXT,
    reply       TEXT NOT NULL,
    citations   TEXT,                 -- JSON list
    created_at  TEXT NOT NULL
);

-- Backend refund replies and the simulated send commit atomically. The backend
-- permits one refund ticket per thread, so this is also the delivery key.
CREATE TABLE IF NOT EXISTS refund_replies (
    thread_id TEXT PRIMARY KEY,
    reply TEXT NOT NULL,
    citations TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def now() -> str:
    """UTC timestamp as an ISO-8601 string (what every created_at column stores)."""
    return datetime.now(timezone.utc).isoformat()


def get_conn() -> sqlite3.Connection:
    """Open a connection with row access by name and FK enforcement on."""
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Create all tables if they don't already exist (idempotent)."""
    with get_conn() as conn:
        conn.executescript(SCHEMA)
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(threads)")}
        if "checkpoint_backend" not in columns:
            conn.execute("ALTER TABLE threads ADD COLUMN checkpoint_backend TEXT NOT NULL DEFAULT 'sqlite'")


# --- Small write helpers used by tools / nodes --------------------------------

def log_action(
    action: str,
    payload: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    thread_id: str | None = None,
    customer_id: str | None = None,
) -> None:
    """Append one row to actions_log. Called by every tool for the audit trail."""
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO actions_log (thread_id, customer_id, action, payload, result, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                thread_id,
                customer_id,
                action,
                json.dumps(payload) if payload is not None else None,
                json.dumps(result) if result is not None else None,
                now(),
            ),
        )


def record_approval(thread_id: str, action: str, payload: dict[str, Any]) -> int:
    """Get-or-create a pending approval row for this thread; return its id.

    IMPORTANT: LangGraph re-executes the code *before* an interrupt() when a paused
    run resumes. If this blindly INSERTed, each resume would leave a duplicate,
    forever-'pending' ghost row in the staff queue. So we reuse an existing pending
    row for the same (thread_id, action) and only insert when none exists.
    """
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM approvals WHERE thread_id = ? AND action = ? AND status = 'pending'"
            " ORDER BY id DESC LIMIT 1",
            (thread_id, action),
        ).fetchone()
        if existing:
            return int(existing["id"])
        cur = conn.execute(
            "INSERT INTO approvals (thread_id, action, payload, status, created_at)"
            " VALUES (?, ?, ?, 'pending', ?)",
            (thread_id, action, json.dumps(payload), now()),
        )
        return int(cur.lastrowid)


def get_pending_approvals(checkpoint_backend: str | None = None) -> list[dict[str, Any]]:
    """All approvals awaiting a staff decision — the admin dashboard's work queue."""
    with get_conn() as conn:
        query = (
            "SELECT a.id, a.thread_id, a.action, a.payload, a.created_at FROM approvals a"
            " LEFT JOIN threads t ON t.id = a.thread_id WHERE a.status = 'pending'"
        )
        parameters = ()
        if checkpoint_backend is not None:
            query += " AND COALESCE(t.checkpoint_backend, 'sqlite') = ?"
            parameters = (checkpoint_backend,)
        rows = conn.execute(query + " ORDER BY a.id", parameters).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["payload"] = json.loads(d["payload"]) if d["payload"] else {}
        out.append(d)
    return out


def get_approval(approval_id: int) -> dict[str, Any] | None:
    """Read one approval, including its current decision status."""
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["payload"] = json.loads(result["payload"]) if result["payload"] else {}
    return result


def create_thread(thread_id: str, customer_id: str, checkpoint_backend: str = "sqlite") -> None:
    """Register a conversation independently of its graph checkpoints."""
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO threads (id, customer_id, checkpoint_backend, created_at) VALUES (?, ?, ?, ?)",
            (thread_id, customer_id, checkpoint_backend, now()),
        )


def get_customer(customer_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT id, name FROM customers WHERE id = ?", (customer_id,)).fetchone()
    return dict(row) if row is not None else None


def get_stored_facts(customer_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, fact, created_at FROM stored_facts WHERE customer_id = ? ORDER BY id",
            (customer_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def add_stored_facts(customer_id: str, facts: list[str]) -> int:
    cleaned = [f.strip() for f in facts if isinstance(f, str) and f.strip()]
    if not cleaned or not customer_id:
        return 0
    with get_conn() as conn:
        if conn.execute("SELECT 1 FROM customers WHERE id = ?", (customer_id,)).fetchone() is None:
            return 0
        existing = {
            row["fact"]
            for row in conn.execute("SELECT fact FROM stored_facts WHERE customer_id = ?", (customer_id,)).fetchall()
        }
        inserted = 0
        for fact in cleaned:
            item = fact[:240]
            if item in existing:
                continue
            conn.execute(
                "INSERT INTO stored_facts (customer_id, fact, created_at) VALUES (?, ?, ?)",
                (customer_id, item, now()),
            )
            existing.add(item)
            inserted += 1
        return inserted


def get_thread(thread_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM threads WHERE id = ?", (thread_id,)).fetchone()
    return dict(row) if row is not None else None


def latest_response_for_thread(thread_id: str) -> dict[str, Any] | None:
    """The most recent persisted reply for a thread (used to notify the customer)."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT reply, citations, created_at FROM responses WHERE thread_id = ?"
            " ORDER BY id DESC LIMIT 1",
            (thread_id,),
        ).fetchone()
    return dict(row) if row else None


def decide_approval(approval_id: int, approved: bool, decided_by: str = "human") -> None:
    """Mark an approval approved/rejected (mirrors the LangGraph resume decision)."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE approvals SET status = ?, decided_by = ?, decided_at = ? WHERE id = ?",
            ("approved" if approved else "rejected", decided_by, now(), approval_id),
        )


def save_response(
    thread_id: str,
    reply: str,
    citations: list[str],
    customer_id: str | None = None,
    ticket_id: str | None = None,
) -> None:
    """Persist the final outgoing reply (called by the respond node)."""
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO responses (thread_id, customer_id, ticket_id, reply, citations, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (thread_id, customer_id, ticket_id, reply, json.dumps(citations), now()),
        )


def save_refund_response(thread_id: str, reply: str, citations: list[str], customer_id: str | None) -> str:
    """Atomic, replay-safe final response and simulated delivery for a refund."""
    with get_conn() as conn:
        conn.execute('BEGIN IMMEDIATE')
        existing = conn.execute('SELECT reply FROM refund_replies WHERE thread_id = ?', (thread_id,)).fetchone()
        if existing:
            return existing['reply']
        timestamp = now()
        encoded_citations = json.dumps(citations)
        conn.execute('INSERT INTO refund_replies VALUES (?, ?, ?, ?)',
                     (thread_id, reply, encoded_citations, timestamp))
        conn.execute(
            'INSERT INTO responses (thread_id, customer_id, reply, citations, created_at) VALUES (?, ?, ?, ?, ?)',
            (thread_id, customer_id, reply, encoded_citations, timestamp),
        )
        conn.execute(
            'INSERT INTO actions_log (thread_id, customer_id, action, payload, result, created_at) '
            "VALUES (?, ?, 'send_reply', ?, ?, ?)",
            (thread_id, customer_id, json.dumps({'text': reply}),
             json.dumps({'status': 'sent', 'chars': len(reply)}), timestamp),
        )
        return reply
