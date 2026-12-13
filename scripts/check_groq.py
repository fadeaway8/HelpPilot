"""Diagnose Groq access without printing credentials or modifying settings."""
import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proxy', help='An explicitly trusted HTTP proxy URL; otherwise use environment settings.')
    parser.add_argument('--chat', action='store_true', help='Also make a short request to each configured model.')
    parser.add_argument('--timeout', type=float, default=20)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')

    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project))
    from helppilot import config
    import httpx
    from groq import APIConnectionError, APIStatusError, Groq

    key = os.getenv('GROQ_API_KEY', '')
    if not key or key == 'gsk_your_key_here':
        print('FAIL: Configure a valid GROQ_API_KEY in the project .env file.')
        return 1

    def safe_message(body):
        error = body.get('error', body) if isinstance(body, dict) else body
        if isinstance(error, dict):
            error = {field: error[field] for field in ('message', 'type', 'code') if field in error}
        return str(error).replace(key, '[REDACTED]')[:800]

    models = list(dict.fromkeys((config.TRIAGE_MODEL, config.SOLVER_MODEL, config.REVIEWER_MODEL)))
    print('Proxy: explicit trusted proxy' if args.proxy else 'Proxy: environment configuration')
    print('No credentials will be printed.')
    try:
        with httpx.Client(proxy=args.proxy, timeout=args.timeout) as transport:
            with Groq(api_key=key, http_client=transport, max_retries=0) as client:
                available = {model.id for model in client.models.list().data}
                print('PASS: models.list HTTP 200')
                missing = [model for model in models if model not in available]
                for model in models:
                    print(f"{'FAIL' if model in missing else 'PASS'}: model available: {model}")
                if missing:
                    return 1
                if args.chat:
                    for model in models:
                        client.chat.completions.create(
                            model=model, messages=[{'role': 'user', 'content': 'Reply OK.'}],
                            max_completion_tokens=16,
                        )
                        print(f'PASS: chat HTTP 200: {model}')
        return 0
    except APIStatusError as error:
        print(f'FAIL: Groq HTTP {error.status_code}')
        print('Provider error:', safe_message(error.body))
        reference = {name: error.response.headers[name] for name in ('x-request-id', 'cf-ray')
                     if name in error.response.headers}
        if reference:
            print('Support reference:', reference)
        if error.status_code == 403:
            print('Check permitted network access and Groq account/project permissions before retrying the conversation.')
    except (APIConnectionError, httpx.HTTPError) as error:
        print(f'FAIL: network connection ({type(error).__name__})')
        print('Check the configured proxy address, local listener, and network connectivity.')
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
