"""Run ChatSSEUser and RefundConflictUser separately; see docs/WEEK4_ACCEPTANCE.md."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
import uuid

from locust import HttpUser, between, events, task
from locust.stats import PERCENTILES_TO_REPORT, StatsCSV
import requests


CHAT_NAME = '/api/v1/chat/stream [SSE total]'
REFUND_NAME = '/api/v1/refund/approve'


@events.init.add_listener
def final_snapshot(environment, **kwargs):
    # The periodic CSV writer may lag the final in-flight request. Export a
    # separate snapshot after users have stopped, without racing that writer.
    def export(exit_code, **unused):
        prefix = environment.parsed_options.csv_prefix
        if not prefix:
            return
        exporter = StatsCSV(environment, PERCENTILES_TO_REPORT)
        for suffix, write in (('_final_stats.csv', exporter.requests_csv),
                              ('_final_failures.csv', exporter.failures_csv)):
            with Path(prefix + suffix).open('w', encoding='utf-8', newline='') as output:
                write(csv.writer(output))
        Path(prefix + '_metadata.json').write_text(json.dumps({
            'finished_at': datetime.now(timezone.utc).isoformat(), 'exit_code': exit_code,
            'llm_mode': environment.parsed_options.llm_mode,
            'users': environment.parsed_options.num_users,
            'spawn_rate': environment.parsed_options.spawn_rate,
            'run_time': environment.parsed_options.run_time,
            'health': getattr(environment, 'benchmark_health', None),
            'qps_scope': 'POST endpoints only; exclude SSE_METRIC',
        }, indent=2), encoding='utf-8')
    environment.events.quit.add_listener(export)


@events.init_command_line_parser.add_listener
def options(parser):
    parser.add_argument('--llm-mode', choices=('mock', 'real'), default='mock')
    parser.add_argument('--refund-fixtures', default='', help='Manifest from scripts/benchmark_refunds.py prepare')


@events.test_start.add_listener
def preflight(environment, **kwargs):
    try:
        with requests.Session() as client:
            client.trust_env = False
            response = client.get(environment.host.rstrip('/') + '/health', timeout=10)
            response.raise_for_status()
            health = response.json()
            environment.benchmark_health = health
            if health['llm_mode'] != environment.parsed_options.llm_mode:
                raise ValueError('Server llm_mode does not match --llm-mode')
            if any(cls.__name__ == 'RefundConflictUser' for cls in environment.user_classes):
                if health['checkpoint_backend'] != 'postgres':
                    raise ValueError('Refund benchmark requires PostgreSQL')
                manifest = json.loads(Path(environment.parsed_options.refund_fixtures).read_text(encoding='utf-8'))
                environment.refund_threads = [item['thread_id'] for item in manifest['fixtures']]
                if not environment.refund_threads or len(set(environment.refund_threads)) != len(environment.refund_threads):
                    raise ValueError('Expected nonempty unique fixture threads')
                for thread in environment.refund_threads:
                    ticket = client.get(environment.host.rstrip('/') + f'/api/v1/refund/{thread}', timeout=10)
                    ticket.raise_for_status()
                    if ticket.json()['status'] != 'PENDING':
                        raise ValueError('Use a fresh PENDING fixture manifest for each run')
    except Exception as error:
        print(f'Benchmark preflight failed: {type(error).__name__}: {error}')
        environment.process_exit_code = 1
        environment.runner.quit()


@events.quitting.add_listener
def require_requests(environment, **kwargs):
    if not environment.stats.total.num_requests:
        environment.process_exit_code = 1


class ChatSSEUser(HttpUser):
    wait_time = between(0.2, 0.8)

    def on_start(self):
        self.client.trust_env = False

    @task
    def chat(self):
        started = time.perf_counter()
        ttft = None
        length = 0
        terminal = False
        done = False
        with self.client.post('/api/v1/chat/stream', json={
            'thread_id': 'load-' + uuid.uuid4().hex,
            'message': 'SKU-9021 耳机拆封后能退货吗？',
        }, stream=True, timeout=(5, 120), catch_response=True, name=CHAT_NAME) as response:
            try:
                if response.status_code != 200:
                    raise ValueError(f'HTTP {response.status_code}')
                if 'text/event-stream' not in response.headers.get('Content-Type', ''):
                    raise ValueError('Expected SSE content type')
                response.encoding = 'utf-8'
                # Default 512-byte buffering would bias TTFT upwards.
                for line in response.iter_lines(chunk_size=1, decode_unicode=True):
                    if time.perf_counter() - started > 120:
                        raise ValueError('SSE exceeded total deadline')
                    if not line.startswith('data:'):
                        continue
                    data = line[5:].strip()
                    length += len(data.encode('utf-8'))
                    if data == '[DONE]':
                        done = True
                        break
                    payload = json.loads(data)
                    if payload.get('type') == 'error':
                        raise ValueError(f"SSE error {payload.get('status')}: {payload.get('detail')}")
                    if payload.get('type') == 'token' and payload.get('content') and ttft is None:
                        ttft = (time.perf_counter() - started) * 1000
                    if payload.get('type') in ('result', 'interrupt'):
                        terminal = True
                if not done or not terminal or ttft is None:
                    raise ValueError('SSE missing token, terminal event or [DONE]')
                response.success()
                self.environment.events.request.fire(
                    request_type='SSE_METRIC', name='TTFT (First Token Latency)',
                    response_time=ttft, response_length=0, exception=None, context={},
                )
            except Exception as error:
                response.failure(str(error))
            finally:
                # stream=True normally measures headers only. Count the full stream.
                response.request_meta['response_time'] = (time.perf_counter() - started) * 1000
                response.request_meta['response_length'] = length
                response.close()


class RefundConflictUser(HttpUser):
    wait_time = between(0.2, 0.8)

    def on_start(self):
        self.client.trust_env = False

    @task
    def approve(self):
        thread = random.choice(self.environment.refund_threads)
        with self.client.post(REFUND_NAME, json={
            'thread_id': thread, 'action': 'approve', 'approver_id': 'admin-loadtest',
        }, headers={'X-Idempotency-Key': uuid.uuid4().hex}, timeout=(5, 30),
            catch_response=True, name=REFUND_NAME) as response:
            if response.status_code in (202, 409):
                response.request_meta['name'] = f'{REFUND_NAME} [{response.status_code}]'
                response.success()
            else:
                response.failure(f'Unexpected HTTP {response.status_code}: {response.text[:200]}')
