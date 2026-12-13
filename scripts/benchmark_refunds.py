"""Prepare fresh real approval interrupts, or verify their final SQL ledger.

Uses dedicated helppilot_w4_* databases and project tmp/ data only. No API test
backdoor is added. Run both commands against the same running API and data dir.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit, urlunsplit

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts import prepare_refund_acceptance as acceptance


async def verify(args, uri, manifest):
    import httpx
    from psycopg import AsyncConnection
    from psycopg.rows import dict_row

    fixtures = manifest['fixtures']
    threads = [item['thread_id'] for item in fixtures]
    if manifest['database'] != args.database or not threads or len(set(threads)) != len(threads):
        raise ValueError('Manifest database/fixtures do not match this verification.')
    async with httpx.AsyncClient(base_url=args.base_url, trust_env=False, timeout=10) as client:
        deadline = time.monotonic() + args.poll_timeout
        while True:
            responses = await asyncio.gather(*(client.get(f'/api/v1/refund/{thread}') for thread in threads))
            for response in responses:
                response.raise_for_status()
            statuses = [response.json()['status'] for response in responses]
            if all(status == 'COMPLETED' for status in statuses):
                break
            if 'FAILED' in statuses or 'REJECTED' in statuses or time.monotonic() >= deadline:
                raise RuntimeError(f'Expected all COMPLETED, observed: {statuses}')
            await asyncio.sleep(0.5)
        async with await AsyncConnection.connect(uri, row_factory=dict_row) as conn:
            cursor = await conn.execute('''
                SELECT t.thread_id, t.order_id, t.status, t.amount, t.version, t.retry_count,
                       t.idempotency_key, r.state AS request_state, r.response,
                       (SELECT count(*) FROM refund_requests q WHERE q.thread_id=t.thread_id) AS decisions,
                       (SELECT count(*) FROM refund_executions e WHERE e.thread_id=t.thread_id) AS executions,
                       e.amount AS execution_amount, e.order_id AS execution_order
                FROM refund_tickets t
                LEFT JOIN refund_requests r ON r.idempotency_key=t.idempotency_key
                LEFT JOIN refund_executions e ON e.thread_id=t.thread_id
                WHERE t.thread_id = ANY(%s) ORDER BY t.thread_id
            ''', (threads,))
            rows = await cursor.fetchall()
        expected = {item['thread_id']: item for item in fixtures}
        if len(rows) != len(threads):
            raise RuntimeError('Missing tickets in the SQL ledger.')
        for row in rows:
            item = expected[row['thread_id']]
            if not (row['status'] == 'COMPLETED' and row['request_state'] == 'DONE'
                    and row['decisions'] == row['executions'] == 1
                    and row['order_id'] == item['order_id']
                    and row['execution_order'] == row['order_id']
                    and row['execution_amount'] == row['amount']
                    and row['response'] and row['response'].get('status') == 'COMPLETED'
                    and row['response'].get('thread_id') == row['thread_id']
                    and row['response'].get('final_reply')):
                raise RuntimeError(f"Ledger verification failed for {row['thread_id']}")
            body = {'thread_id': row['thread_id'], 'action': 'approve', 'approver_id': 'admin-loadtest'}
            for _ in range(2):
                replay = await client.post('/api/v1/refund/approve', json=body,
                                           headers={'X-Idempotency-Key': row['idempotency_key']})
                if replay.status_code != 200 or replay.json() != row['response']:
                    raise RuntimeError('Completed same-key replay differed from the saved SQL result.')
        return {'verified_at': datetime.now(timezone.utc).isoformat(), 'database': args.database,
                'tickets': len(rows), 'decisions': sum(row['decisions'] for row in rows),
                'executions': sum(row['executions'] for row in rows), 'duplicate_executions': 0,
                'terminal_status': 'COMPLETED', 'same_key_replay': 'passed',
                'scope': 'simulated SQL refund ledger; no external payment provider'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'verify'))
    parser.add_argument('--database', required=True)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--count', type=int, default=5)
    parser.add_argument('--poll-timeout', type=float, default=180)
    args = parser.parse_args(argv)
    checked = acceptance.arguments(['--database', args.database, '--data-dir', args.data_dir,
                                    '--base-url', args.base_url])
    if not 1 <= args.count <= 100 or not math.isfinite(args.poll_timeout) or args.poll_timeout <= 0:
        parser.error('count must be 1..100 and poll-timeout must be positive')
    from dotenv import load_dotenv
    load_dotenv(PROJECT / '.env')
    parts = urlsplit(os.getenv('TEST_POSTGRES_URI') or os.getenv('DB_URI', ''))
    if parts.scheme not in ('postgres', 'postgresql'):
        parser.error('Configure DB_URI first')
    uri = urlunsplit(parts._replace(path='/' + args.database))
    from psycopg.conninfo import conninfo_to_dict
    if conninfo_to_dict(uri).get('dbname') != args.database:
        parser.error('URI query overrides the selected test database')
    os.environ['DB_URI'] = uri
    os.environ['HELPPILOT_DATA_DIR'] = str(checked.data_dir)
    target = Path(args.manifest)
    try:
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            if args.command == 'prepare':
                if target.exists():
                    raise ValueError('Manifest exists. Use a new manifest for each load run.')
                fixtures = [runner.run(acceptance.run(checked, uri)) for _ in range(args.count)]
                result = {'created_at': datetime.now(timezone.utc).isoformat(),
                          'database': args.database, 'fixtures': fixtures}
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('x', encoding='utf-8') as output:
                    json.dump(result, output, indent=2, ensure_ascii=False)
                print(f'Prepared {len(fixtures)} real PENDING interrupts: {target}')
            else:
                result = runner.run(verify(args, uri, json.loads(target.read_text(encoding='utf-8'))))
                report = target.with_name(target.stem + '-verified.json')
                report.write_text(json.dumps(result, indent=2), encoding='utf-8')
                print(json.dumps(result, indent=2))
        return 0
    except Exception as error:
        print(f'FAIL: {type(error).__name__}; check API, manifest and selected test database.', file=sys.stderr)
        if isinstance(error, (ValueError, RuntimeError)):
            print(str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
