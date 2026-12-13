"""Run against a fresh, waiting refund ticket on a running backend."""
import argparse
import asyncio
from ipaddress import ip_address
from urllib.parse import quote, urlsplit
import uuid
import time

import httpx


def is_loopback_url(url):
    host = urlsplit(url).hostname
    if host and host.rstrip('.').lower() == 'localhost':
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


async def check(args):
    body = {'thread_id': args.thread_id, 'action': args.action,
            'approver_id': args.approver_id, 'reason': args.reason}
    keys = [uuid.uuid4().hex for _ in range(10)]
    # Local API requests must not inherit HTTP_PROXY/ALL_PROXY set for Groq.
    # Remote acceptance endpoints retain their environment proxy configuration.
    local = is_loopback_url(args.base_url)
    if local:
        print('Connection: direct local API (environment proxy disabled).')
    print('Request keys (keep these if a response is lost):', keys, flush=True)
    async with httpx.AsyncClient(base_url=args.base_url.rstrip('/'), timeout=90, trust_env=not local) as client:
        async def submit(key):
            return await client.post('/api/v1/refund/approve', json=body, headers={'X-Idempotency-Key': key})
        responses = await asyncio.gather(*(submit(key) for key in keys), return_exceptions=True)
        failures = [(index, response) for index, response in enumerate(responses) if isinstance(response, Exception)]
        if failures:
            for index, response in enumerate(responses):
                if isinstance(response, Exception):
                    print(index, keys[index], type(response).__name__)
                else:
                    print(index, keys[index], response.status_code, response.text)
            raise SystemExit(
                'FAIL: response delivery failed; this does not prove the decision failed. '
                'Query the conversation and saved decision before retrying. '
                'An accepted decision must use its original request and idempotency key.'
            )
        statuses = [response.status_code for response in responses]
        print('Concurrent HTTP statuses:', statuses)
        if sorted(statuses) != [202] + [409] * 9:
            for index, response in enumerate(responses):
                print(index, keys[index], response.status_code, response.text)
            raise SystemExit('FAIL: expected exactly one 202 and nine 409 responses. Use a fresh PENDING ticket.')
        winner = statuses.index(202)
        print('Winning X-Idempotency-Key:', keys[winner])
        try:
            retry = await submit(keys[winner])
        except httpx.HTTPError as error:
            raise SystemExit(f'FAIL: same-key retry response failed ({type(error).__name__}). Keep the winning key and inspect the conversation.') from None
        if retry.status_code not in (200, 202):
            raise SystemExit(f'FAIL: same-key retry was not accepted or completed: {retry.text}')
        deadline = time.monotonic() + getattr(args, 'poll_timeout', 180)
        while True:
            status = await client.get(f'/api/v1/refund/{quote(args.thread_id, safe="")}')
            status.raise_for_status()
            outcome = status.json()
            if outcome['status'] in ('COMPLETED', 'REJECTED', 'FAILED'):
                break
            if time.monotonic() >= deadline:
                raise SystemExit('FAIL: still PROCESSING. Keep the winning key; the compensation scanner may finish it later.')
            await asyncio.sleep(0.2)
        expected = 'COMPLETED' if args.action == 'approve' else 'REJECTED'
        if outcome['status'] != expected:
            raise SystemExit(f'FAIL: asynchronous execution requires manual review: {outcome}')
        final, replay = await submit(keys[winner]), await submit(keys[winner])
        if (final.status_code != 200 or replay.status_code != 200 or final.json() != replay.json()
                or final.json().get('status') != expected or final.json().get('final_reply') != outcome['final_reply']):
            raise SystemExit('FAIL: completed same-key retries did not return the saved terminal result.')
        print('PASS: one 202 accepted decision; asynchronous completion and same-key 200 replay verified.')
        print('Result:', final.json())
        print('Use the SQL in docs/WEEK2_REFUNDS.md to verify exactly one execution receipt.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--thread-id', required=True)
    parser.add_argument('--approver-id', default='staff-concurrency-test')
    parser.add_argument('--action', choices=('approve', 'reject'), default='approve')
    parser.add_argument('--reason', default='')
    parser.add_argument('--poll-timeout', type=float, default=180)
    asyncio.run(check(parser.parse_args()))
