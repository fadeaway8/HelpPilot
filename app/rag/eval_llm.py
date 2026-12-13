"""Pace evaluation requests; retry transient failures and honor Groq cooldowns."""
import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import re
from threading import Lock
from time import monotonic

from groq import APIConnectionError, APIStatusError, RateLimitError
from langchain_groq import ChatGroq
from pydantic import PrivateAttr


class RequestGate:
    """Shared by answer generation and Ragas (which runs in a worker thread)."""
    def __init__(self, interval=15.0):
        if not math.isfinite(interval) or interval < 0:
            raise ValueError('Request interval must be finite and nonnegative.')
        self.interval = interval
        self._next_request = 0.0
        self._lock = Lock()

    async def wait(self):
        while True:
            with self._lock:
                now = monotonic()
                delay = self._next_request - now
                if delay <= 0:
                    self._next_request = now + self.interval
                    return
            # Check the deadline again on wake: another request may have received
            # a 429 and extended the cooldown in the meantime.
            await asyncio.sleep(delay)

    def defer(self, seconds):
        with self._lock:
            self._next_request = max(self._next_request, monotonic() + seconds)


def retry_delay(error, attempt):
    """Use Retry-After, then Groq's message, then bounded exponential backoff."""
    retry_after = error.response.headers.get('retry-after')
    if retry_after:
        try:
            seconds = float(retry_after)
        except ValueError:
            try:
                deadline = parsedate_to_datetime(retry_after)
                seconds = (deadline - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                seconds = None
        if seconds is not None and math.isfinite(seconds) and seconds >= 0:
            return seconds + 1.0
    body = error.body
    detail = body.get('error', body) if isinstance(body, dict) else body
    message = detail.get('message', '') if isinstance(detail, dict) else str(detail)
    match = re.search(r'try again in\s+((?:\d+(?:\.\d+)?(?:ms|s|m|h|d))+)', message, re.IGNORECASE)
    if match:
        units = {'ms': .001, 's': 1, 'm': 60, 'h': 3600, 'd': 86400}
        seconds = sum(float(value) * units[unit.lower()]
                      for value, unit in re.findall(r'(\d+(?:\.\d+)?)(ms|s|m|h|d)', match[1], re.IGNORECASE))
        return seconds + 1.0
    return min(2 ** attempt, 60) + 1.0


class EvaluationChatGroq(ChatGroq):
    """Keep provider retries at one layer, including internal Ragas fan-out."""
    _gate: RequestGate = PrivateAttr()
    _rate_limit_retries: int = PrivateAttr()
    _transient_retries: int = PrivateAttr()
    _max_rate_limit_wait: float = PrivateAttr()

    def __init__(self, *, gate, rate_limit_retries=6, transient_retries=3, max_rate_limit_wait=120, **kwargs):
        if any(not isinstance(value, int) or value < 0 for value in (rate_limit_retries, transient_retries)):
            raise ValueError('Retry counts must be nonnegative integers.')
        if not math.isfinite(max_rate_limit_wait) or max_rate_limit_wait < 0:
            raise ValueError('Maximum rate limit wait must be finite and nonnegative.')
        super().__init__(max_retries=0, **kwargs)
        self._gate = gate
        self._rate_limit_retries = rate_limit_retries
        self._transient_retries = transient_retries
        self._max_rate_limit_wait = max_rate_limit_wait

    def _combine_llm_outputs(self, llm_outputs):
        # Groq may return completion_tokens_details=None for one response and a
        # dictionary for the next. langchain-groq 1.1.3 stores the initial None,
        # then tries `nested_key in None` while aggregating a Ragas prompt batch.
        # Omit unknown usage values in a COPY, retaining real counters (including
        # zeros), message usage metadata, and the provider's other output fields.
        def without_nulls(usage):
            return {key: without_nulls(value) if isinstance(value, dict) else value
                    for key, value in usage.items() if value is not None}

        normalized = [
            {**output, 'token_usage': without_nulls(output.get('token_usage') or {})}
            if output is not None else None
            for output in llm_outputs
        ]
        return super()._combine_llm_outputs(normalized)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        rate_attempt = transient_attempt = 0
        while True:
            await self._gate.wait()
            try:
                return await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
            except RateLimitError as error:
                delay = retry_delay(error, rate_attempt)
                # Long waits are opt-in and still bounded by the metric timeout
                # and retry budget. Waiting does not increase the account quota.
                if rate_attempt >= self._rate_limit_retries or delay > self._max_rate_limit_wait:
                    print(f'Groq rate limit persists (suggested cooldown: {delay:.1f}s). Retry later and check the account quota; '
                          'no successful evaluation report will be written.', flush=True)
                    if delay > self._max_rate_limit_wait:
                        print(f'Cooldown exceeds the configured {self._max_rate_limit_wait:.1f}s maximum. '
                              'To allow a longer wait, set --max-rate-limit-wait and a larger --judge-timeout.', flush=True)
                    raise
                rate_attempt += 1
                self._gate.defer(delay)
                print(f'Groq 429: waiting at least {delay:.1f}s before retry '
                      f'{rate_attempt}/{self._rate_limit_retries}.', flush=True)
            except (APIConnectionError, APIStatusError) as error:
                # Match the SDK's transient error categories without enabling
                # its extra 429 retry layer. Auth/permission/invalid requests
                # must still fail immediately rather than be retried blindly.
                if isinstance(error, APIStatusError) and error.status_code not in (408, 409) and error.status_code < 500:
                    raise
                label = f'HTTP {error.status_code}' if isinstance(error, APIStatusError) else type(error).__name__
                if transient_attempt >= self._transient_retries:
                    print(f'Groq {label} persists after {self._transient_retries} retries. '
                          'Check network, proxy, DNS and TLS connectivity before resuming.', flush=True)
                    raise
                delay = min(2 ** (transient_attempt + 1), 30)
                transient_attempt += 1
                self._gate.defer(delay)
                print(f'Groq {label}: waiting at least {delay:.1f}s before network/service retry '
                      f'{transient_attempt}/{self._transient_retries}.', flush=True)
