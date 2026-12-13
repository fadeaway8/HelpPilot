"""MCP-compatible tool registry and invocation router for HelpPilot read/audit tools."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from helppilot import db, rag

router = APIRouter(prefix='/api/v1/mcp', tags=['MCP'])

MCP_TOOL_SPECS: list[dict[str, Any]] = [
    {
        'name': 'check_refund_policy',
        'description': 'Search policy and product FAQ knowledge base with hybrid retrieval.',
        'inputSchema': {
            'type': 'object',
            'properties': {'query': {'type': 'string', 'minLength': 1}},
            'required': ['query'],
            'additionalProperties': False,
        },
        'readOnlyHint': True,
    },
    {
        'name': 'get_order',
        'description': 'Look up an order by order_id (item, amount, status, customer_id).',
        'inputSchema': {
            'type': 'object',
            'properties': {'order_id': {'type': 'string', 'minLength': 1}},
            'required': ['order_id'],
            'additionalProperties': False,
        },
        'readOnlyHint': True,
    },
    {
        'name': 'get_tracking',
        'description': 'Get carrier tracking status and lost-package flag for an order_id.',
        'inputSchema': {
            'type': 'object',
            'properties': {'order_id': {'type': 'string', 'minLength': 1}},
            'required': ['order_id'],
            'additionalProperties': False,
        },
        'readOnlyHint': True,
    },
]


class MCPCallRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)


@router.get('/tools')
async def list_mcp_tools():
    return {'protocol': 'mcp/2025-03-26', 'tools': MCP_TOOL_SPECS}


@router.post('/call')
async def call_mcp_tool(body: MCPCallRequest, request: Request):
    name = body.name
    args = body.arguments
    business = getattr(request.app.state, 'business', None)
    retriever = getattr(request.app.state, 'retriever', None)

    if name == 'check_refund_policy':
        query = args.get('query')
        if not isinstance(query, str) or not query.strip():
            raise HTTPException(422, 'query must be a nonempty string.')
        if retriever is not None:
            results = await retriever.retrieve(query)
        else:
            results = await asyncio.to_thread(rag.retrieve, query, 3)
        payload = {'results': results}
    elif name == 'get_order':
        order_id = args.get('order_id')
        if not isinstance(order_id, str) or not order_id.strip():
            raise HTTPException(422, 'order_id must be a nonempty string.')
        if business is not None:
            row = await business.get_order(order_id)
        else:
            def _fetch():
                with db.get_conn() as conn:
                    r = conn.execute('SELECT * FROM orders WHERE id = ?', (order_id,)).fetchone()
                    return dict(r) if r else None
            row = await asyncio.to_thread(_fetch)
        payload = row if row is not None else {'error': f'No order found with id {order_id}'}
    elif name == 'get_tracking':
        order_id = args.get('order_id')
        if not isinstance(order_id, str) or not order_id.strip():
            raise HTTPException(422, 'order_id must be a nonempty string.')
        if business is not None:
            row = await business.get_order(order_id)
        else:
            def _fetch():
                with db.get_conn() as conn:
                    r = conn.execute(
                        'SELECT id, status, carrier, tracking_number, last_scan FROM orders WHERE id = ?',
                        (order_id,),
                    ).fetchone()
                    return dict(r) if r else None
            row = await asyncio.to_thread(_fetch)
        if row is None:
            payload = {'error': f'No order found with id {order_id}'}
        else:
            payload = {
                'order_id': row['id'],
                'carrier': row.get('carrier'),
                'tracking_number': row.get('tracking_number'),
                'status': row['status'],
                'last_scan': row.get('last_scan'),
                'is_lost': row['status'] == 'lost',
            }
    else:
        raise HTTPException(404, f'MCP tool not exposed: {name}')

    return {
        'content': [{'type': 'text', 'text': json.dumps(payload, ensure_ascii=False)}],
        'isError': 'error' in payload,
    }
