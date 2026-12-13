"""ASGI timing preserves streaming; readiness probes have bounded deadlines; LLM token & route metrics."""
import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
import logging
import time
from typing import Any

from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.concurrency import run_in_threadpool

from helppilot import db

# Inherit Uvicorn's configured INFO handler so duration logs appear by default.
logger = logging.getLogger('uvicorn.error.helppilot.requests')

# Approximate per-1M token USD pricing for routing cost comparison.
_MODEL_PRICE_PER_M: dict[str, tuple[float, float]] = {
    'openai/gpt-oss-20b': (0.10, 0.30),
    'openai/gpt-oss-120b': (0.50, 1.50),
}


@dataclass
class MetricsRegistry:
    http_requests: dict[tuple[str, str, int], int] = field(default_factory=lambda: defaultdict(int))
    http_duration_ms_sum: dict[tuple[str, str], float] = field(default_factory=lambda: defaultdict(float))
    route_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    reviewer_fastpath_skips: int = 0
    llm_calls: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))
    llm_input_tokens: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))
    llm_output_tokens: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))
    estimated_cost_usd: float = 0.0
    estimated_savings_usd: float = 0.0

    def record_http(self, method: str, path: str, status: int, duration_ms: float) -> None:
        self.http_requests[(method, path, status)] += 1
        self.http_duration_ms_sum[(method, path)] += duration_ms

    def record_route(self, route: str) -> None:
        if route:
            self.route_counts[route] += 1

    def record_reviewer_fastpath(self) -> None:
        self.reviewer_fastpath_skips += 1
        # Skipping an unnecessary 120B reviewer call (~600 in + 80 out tokens).
        in_p, out_p = _MODEL_PRICE_PER_M['openai/gpt-oss-120b']
        self.estimated_savings_usd += (600 * in_p + 80 * out_p) / 1_000_000

    def record_llm_usage(self, node: str, model: str, input_tokens: int, output_tokens: int) -> None:
        key = (node, model)
        self.llm_calls[key] += 1
        self.llm_input_tokens[key] += max(0, int(input_tokens))
        self.llm_output_tokens[key] += max(0, int(output_tokens))
        in_p, out_p = _MODEL_PRICE_PER_M.get(model, (0.50, 1.50))
        cost = (max(0, input_tokens) * in_p + max(0, output_tokens) * out_p) / 1_000_000
        self.estimated_cost_usd += cost
        if node == 'triage' and '20b' in model:
            big_in, big_out = _MODEL_PRICE_PER_M['openai/gpt-oss-120b']
            big_cost = (max(0, input_tokens) * big_in + max(0, output_tokens) * big_out) / 1_000_000
            self.estimated_savings_usd += max(0.0, big_cost - cost)

    def snapshot(self) -> dict[str, Any]:
        return {
            'http_requests': [
                {'method': m, 'path': p, 'status': s, 'count': c}
                for (m, p, s), c in sorted(self.http_requests.items())
            ],
            'routes': dict(self.route_counts),
            'reviewer_fastpath_skips': self.reviewer_fastpath_skips,
            'llm_usage': [
                {
                    'node': node,
                    'model': model,
                    'calls': self.llm_calls[(node, model)],
                    'input_tokens': self.llm_input_tokens[(node, model)],
                    'output_tokens': self.llm_output_tokens[(node, model)],
                }
                for (node, model) in sorted(self.llm_calls)
            ],
            'estimated_cost_usd': round(self.estimated_cost_usd, 6),
            'estimated_routing_savings_usd': round(self.estimated_savings_usd, 6),
        }

    def prometheus(self) -> str:
        lines = [
            '# HELP helppilot_http_requests_total Total HTTP requests by method, path and status.',
            '# TYPE helppilot_http_requests_total counter',
        ]
        for (method, path, status), count in sorted(self.http_requests.items()):
            lines.append(
                f'helppilot_http_requests_total{{method="{method}",path="{path}",status="{status}"}} {count}'
            )
        lines.extend([
            '# HELP helppilot_llm_tokens_total LLM tokens processed by node, model and kind.',
            '# TYPE helppilot_llm_tokens_total counter',
        ])
        for (node, model) in sorted(self.llm_calls):
            lines.append(
                f'helppilot_llm_tokens_total{{node="{node}",model="{model}",kind="input"}} '
                f'{self.llm_input_tokens[(node, model)]}'
            )
            lines.append(
                f'helppilot_llm_tokens_total{{node="{node}",model="{model}",kind="output"}} '
                f'{self.llm_output_tokens[(node, model)]}'
            )
        lines.extend([
            '# HELP helppilot_reviewer_fastpath_skips_total Deterministic reviewer fast-path skips.',
            '# TYPE helppilot_reviewer_fastpath_skips_total counter',
            f'helppilot_reviewer_fastpath_skips_total {self.reviewer_fastpath_skips}',
            '# HELP helppilot_estimated_cost_usd Estimated cumulative LLM inference cost in USD.',
            '# TYPE helppilot_estimated_cost_usd gauge',
            f'helppilot_estimated_cost_usd {self.estimated_cost_usd:.6f}',
            '# HELP helppilot_estimated_routing_savings_usd Estimated savings from model tiering and fast-paths.',
            '# TYPE helppilot_estimated_routing_savings_usd gauge',
            f'helppilot_estimated_routing_savings_usd {self.estimated_savings_usd:.6f}',
        ])
        return '\n'.join(lines) + '\n'


metrics = MetricsRegistry()


class RequestTimingMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        start = time.perf_counter()
        status = 500

        async def timed_send(message):
            nonlocal status
            if message['type'] == 'http.response.start':
                status = message['status']
                message['headers'] = list(message.get('headers', [])) + [
                    (b'x-process-time-ms', f'{(time.perf_counter() - start) * 1000:.2f}'.encode()),
                ]
            await send(message)

        try:
            await self.app(scope, receive, timed_send)
        finally:
            duration_ms = (time.perf_counter() - start) * 1000
            metrics.record_http(scope['method'], scope['path'], status, duration_ms)
            logger.info('http_request method=%s path=%s status=%s duration_ms=%.2f',
                        scope['method'], scope['path'], status, duration_ms)


async def readiness(request):
    state = request.app.state

    async def postgres():
        if state.pool is None:
            return 'skipped'
        async with state.pool.connection() as connection:
            await connection.execute('SELECT 1')
        return 'ok'

    async def redis():
        if not await state.redis.ping():
            raise RuntimeError('Redis ping failed')
        return 'ok'

    async def business():
        store = getattr(state, 'business', None)
        if store is not None:
            await store.health_check()
            return 'ok'
        await run_in_threadpool(db.get_thread, '__health__')
        return 'ok'

    async def checkpoint():
        await state.checkpointer.aget_tuple({'configurable': {'thread_id': '__health__'}})
        return 'ok'

    async def probe(name, check):
        try:
            async with asyncio.timeout(state.settings.health_timeout):
                return name, await check()
        except Exception:
            # Never return exception text, DSNs or credentials to a public probe.
            return name, 'down'

    business_key = 'business_postgres' if getattr(state, 'business', None) is not None else 'business_sqlite'
    checks = dict(await asyncio.gather(*(probe(name, check) for name, check in (
        ('postgres', postgres), ('redis', redis), (business_key, business), ('checkpoints', checkpoint),
    ))))
    healthy = all(value != 'down' for value in checks.values())
    return JSONResponse(status_code=200 if healthy else 503, content={
        'status': 'healthy' if healthy else 'degraded', 'dependencies': checks,
        'checkpoint_backend': state.settings.checkpoint_backend,
        'business_backend': 'postgres' if getattr(state, 'business', None) is not None else 'sqlite',
        'rag_backend': 'disabled_mock' if state.settings.mock_llm else ('postgres' if state.retriever is not None else 'chroma'),
        'llm_mode': 'mock' if state.settings.mock_llm else 'real',
    })


def render_metrics(request):
    accept = request.headers.get('accept', '')
    fmt = request.query_params.get('format', '')
    if fmt == 'prometheus' or 'text/plain' in accept:
        return PlainTextResponse(metrics.prometheus(), media_type='text/plain; version=0.0.4; charset=utf-8')
    return JSONResponse(metrics.snapshot())
