import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app import main as api
from app.core.config import BackendSettings
from helppilot import config, db, graph


class Week4Tests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.addCleanup(gc.collect)
        self.enterContext(patch.object(config, 'DB_PATH', Path(directory) / 'business.sqlite'))
        self.enterContext(patch.object(config, 'CHECKPOINT_DB_PATH', Path(directory) / 'checkpoint.sqlite'))
        self.enterContext(patch.object(config, 'GROQ_API_KEY', ''))
        self.enterContext(patch.dict(os.environ, {'DB_URI': '', 'MOCK_LLM': 'true',
                                                'MOCK_LLM_TTFT_MS': '1', 'MOCK_LLM_TOKEN_INTERVAL_MS': '1'}))
        self.enterContext(patch.object(graph, '_llm', side_effect=AssertionError('External model used in mock mode')))
        self.client = self.enterContext(TestClient(api.app))
        self.ping = self.enterContext(patch.object(api.app.state.redis, 'ping', new_callable=AsyncMock, return_value=True))
        with db.get_conn() as conn:
            conn.execute('INSERT INTO customers (id,name,email,created_at) VALUES (?,?,?,?)',
                         ('CUST-1001', 'Test', 'test@example.com', db.now()))

    def test_mock_stream_uses_real_graph_checkpoints_and_persistence_without_key(self):
        response = self.client.post('/api/v1/chat/stream', json={'thread_id': 'mock-check', 'message': 'hello'})
        self.assertEqual(response.status_code, 200, response.text)
        data = [line[6:] for line in response.text.splitlines() if line.startswith('data: ')]
        self.assertEqual(data[-1], '[DONE]')
        events = [json.loads(line) for line in data[:-1]]
        tokens = [event['content'] for event in events if event['type'] == 'token']
        self.assertEqual(len(tokens), 12)
        result = next(event for event in events if event['type'] == 'result')
        self.assertEqual(result['reply'], ''.join(tokens))
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(self.client.get('/api/v1/threads/mock-check').json()['reply'], result['reply'])
        self.assertGreaterEqual(float(response.headers['X-Process-Time-Ms']), 0)

    def test_healthy_dependencies_and_mode_are_visible(self):
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['status'], 'healthy')
        self.assertEqual(response.json()['dependencies'], {
            'postgres': 'skipped', 'redis': 'ok', 'business_sqlite': 'ok', 'checkpoints': 'ok'})
        self.assertEqual(response.json()['llm_mode'], 'mock')
        self.assertEqual(response.json()['rag_backend'], 'disabled_mock')

    def test_redis_outage_degrades_readiness_but_liveness_survives(self):
        self.ping.side_effect = RuntimeError('secret connection URI')
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()['dependencies']['redis'], 'down')
        self.assertNotIn('secret', response.text)
        self.assertIn('X-Process-Time-Ms', response.headers)
        self.assertEqual(self.client.get('/live').status_code, 200)
        self.assertIn('X-Process-Time-Ms', self.client.get('/missing').headers)

    def test_probe_times_out(self):
        async def hang():
            await asyncio.sleep(10)
        self.ping.side_effect = hang
        api.app.state.settings = replace(api.app.state.settings, health_timeout=0.01)
        self.assertEqual(self.client.get('/health').status_code, 503)

    def test_postgres_outage_is_reported_alongside_healthy_redis(self):
        class FailedPool:
            @asynccontextmanager
            async def connection(self):
                raise RuntimeError('postgres unavailable')
                yield
        api.app.state.pool = FailedPool()
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()['dependencies']['postgres'], 'down')
        self.assertEqual(response.json()['dependencies']['redis'], 'ok')

    def test_invalid_mock_config(self):
        for values in ({'MOCK_LLM': 'maybe'}, {'MOCK_LLM_TTFT_MS': '-1'},
                       {'MOCK_LLM_TOKEN_INTERVAL_MS': 'nan'}, {'HEALTH_CHECK_TIMEOUT': '0'}):
            with patch.dict(os.environ, values), self.assertRaises(ValueError):
                BackendSettings()


if __name__ == '__main__':
    unittest.main()
