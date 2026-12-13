"""No-network checks for Groq evaluation pacing and 429 recovery."""
import asyncio
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
import unittest
from unittest.mock import AsyncMock, Mock, patch

from groq import APIConnectionError, APIStatusError, APITimeoutError, AuthenticationError, RateLimitError
import httpx
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_groq import ChatGroq

from app.rag.eval_llm import EvaluationChatGroq, RequestGate, retry_delay


def limited(*, headers=None, message='Please try again in 6.5775s.'):
    response = httpx.Response(429, headers=headers, request=httpx.Request('POST', 'https://api.groq.com/openai/v1/chat/completions'))
    return RateLimitError('rate limited', response=response, body={'error': {'message': message}})


class RetryDelayTests(unittest.TestCase):
    def test_retry_after_header_takes_priority_and_adds_margin(self):
        self.assertEqual(retry_delay(limited(headers={'retry-after': '8'}), 0), 9)

    def test_screenshot_message_is_supported_without_header(self):
        self.assertAlmostEqual(retry_delay(limited(), 0), 7.5775)

    def test_compound_wait_duration_and_fallback(self):
        self.assertEqual(retry_delay(limited(message='Please try again in 1m2.5s.'), 0), 63.5)
        self.assertEqual(retry_delay(limited(message='Please try again in 50ms.'), 0), 1.05)
        self.assertEqual(retry_delay(limited(message='Limit exceeded.'), 3), 9)

    def test_invalid_header_does_not_bypass_message_cooldown(self):
        for value in ('nan', 'inf', '-1', 'invalid'):
            self.assertAlmostEqual(retry_delay(limited(headers={'retry-after': value}), 0), 7.5775)


class GateTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_spacing_and_shared_cooldown(self):
        now = [100.0]
        waits = []
        async def advance(seconds):
            waits.append(seconds)
            now[0] += seconds
        gate = RequestGate(15)
        with patch('app.rag.eval_llm.monotonic', side_effect=lambda: now[0]), \
                patch('app.rag.eval_llm.asyncio.sleep', side_effect=advance):
            await gate.wait()
            await gate.wait()
            gate.defer(30)
            await gate.wait()
        self.assertEqual(waits, [15, 30])
        self.assertEqual(now[0], 145)

    async def test_waking_request_rechecks_extended_cooldown(self):
        now = [100.0]
        waits = []
        gate = RequestGate(15)
        async def advance(seconds):
            waits.append(seconds)
            if len(waits) == 1:
                gate.defer(25)
            now[0] += seconds
        with patch('app.rag.eval_llm.monotonic', side_effect=lambda: now[0]), \
                patch('app.rag.eval_llm.asyncio.sleep', side_effect=advance):
            await gate.wait()
            await gate.wait()
        self.assertEqual(waits, [15, 10])

    def test_invalid_interval_is_rejected(self):
        for interval in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                RequestGate(interval)


class ChatRetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.gate = Mock()
        self.gate.wait = AsyncMock()
        self.model = EvaluationChatGroq(model='test-model', api_key='test-key', gate=self.gate, rate_limit_retries=2)
        self.result = ChatResult(generations=[])

    async def test_429_recovers_without_repeating_other_metrics(self):
        with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=[limited(), self.result])) as generate, \
                redirect_stdout(io.StringIO()) as output:
            result = await self.model._agenerate([])
        self.assertIs(result, self.result)
        self.assertEqual(generate.await_count, 2)
        self.assertEqual(self.gate.wait.await_count, 2)
        self.gate.defer.assert_called_once()
        self.assertAlmostEqual(self.gate.defer.call_args.args[0], 7.5775)
        self.assertIn('Groq 429', output.getvalue())
        self.assertEqual(self.model.max_retries, 0)

    async def test_exhausted_retries_raise_and_never_fake_a_score(self):
        with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=limited())) as generate, \
                redirect_stdout(io.StringIO()):
            with self.assertRaises(RateLimitError):
                await self.model._agenerate([])
        self.assertEqual(generate.await_count, 3)

    async def test_daily_quota_does_not_sleep_for_hours(self):
        with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=limited(headers={'retry-after': '3600'}))) as generate, \
                redirect_stdout(io.StringIO()):
            with self.assertRaises(RateLimitError):
                await self.model._agenerate([])
        self.assertEqual(generate.await_count, 1)
        self.gate.defer.assert_not_called()

    async def test_long_wait_opt_in_handles_the_reported_daily_cooldown(self):
        model = EvaluationChatGroq(model='test-model', api_key='test-key', gate=self.gate,
                                   max_rate_limit_wait=900, rate_limit_retries=1)
        error = limited(message='Please try again in 6m3.744s.')
        with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=[error, self.result])) as generate, \
                redirect_stdout(io.StringIO()):
            self.assertIs(await model._agenerate([]), self.result)
        self.assertEqual(generate.await_count, 2)
        self.assertAlmostEqual(self.gate.defer.call_args.args[0], 364.744)

    async def test_long_wait_still_respects_the_configured_cap(self):
        model = EvaluationChatGroq(model='test-model', api_key='test-key', gate=self.gate, max_rate_limit_wait=900)
        with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=limited(headers={'retry-after': '1800'}))) as generate, \
                redirect_stdout(io.StringIO()):
            with self.assertRaises(RateLimitError):
                await model._agenerate([])
        self.assertEqual(generate.await_count, 1)
        self.gate.defer.assert_not_called()

    def test_invalid_maximum_wait_is_rejected(self):
        for seconds in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                EvaluationChatGroq(model='test-model', api_key='test-key', gate=self.gate, max_rate_limit_wait=seconds)

    async def test_non_rate_limit_error_is_not_retried(self):
        response = httpx.Response(401, request=httpx.Request('POST', 'https://api.groq.com/openai/v1/chat/completions'))
        error = AuthenticationError('invalid key', response=response, body={})
        with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=error)) as generate:
            with self.assertRaises(AuthenticationError):
                await self.model._agenerate([])
        self.assertEqual(generate.await_count, 1)
        self.gate.defer.assert_not_called()


class TransientRetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.gate = Mock()
        self.gate.wait = AsyncMock()
        self.model = EvaluationChatGroq(model='test-model', api_key='test-key', gate=self.gate,
                                        transient_retries=2, rate_limit_retries=1)
        self.request = httpx.Request('POST', 'https://api.groq.com/openai/v1/chat/completions')
        self.result = ChatResult(generations=[])

    async def test_connection_failure_then_success_retries_only_the_current_request(self):
        error = APIConnectionError(request=self.request)
        with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=[error, self.result])) as generate, \
                redirect_stdout(io.StringIO()) as output:
            result = await self.model._agenerate([])
        self.assertIs(result, self.result)
        self.assertEqual(generate.await_count, 2)
        self.gate.defer.assert_called_once_with(2)
        self.assertIn('network/service retry 1/2', output.getvalue())

    async def test_connection_retry_budget_is_bounded(self):
        with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=APIConnectionError(request=self.request))) as generate, \
                redirect_stdout(io.StringIO()) as output:
            with self.assertRaises(APIConnectionError):
                await self.model._agenerate([])
        self.assertEqual(generate.await_count, 3)
        self.assertEqual([call.args[0] for call in self.gate.defer.call_args_list], [2, 4])
        self.assertIn('before resuming', output.getvalue())

    async def test_timeout_is_retried_and_cancellation_is_not(self):
        with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=[APITimeoutError(request=self.request), self.result])), \
                redirect_stdout(io.StringIO()):
            self.assertIs(await self.model._agenerate([]), self.result)
        with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=asyncio.CancelledError())) as generate:
            with self.assertRaises(asyncio.CancelledError):
                await self.model._agenerate([])
        self.assertEqual(generate.await_count, 1)

    async def test_transient_http_statuses_are_retried(self):
        for status in (408, 409, 500, 502, 503):
            with self.subTest(status=status):
                error = APIStatusError('temporary failure', response=httpx.Response(status, request=self.request), body={})
                with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=[error, self.result])) as generate, \
                        redirect_stdout(io.StringIO()):
                    self.assertIs(await self.model._agenerate([]), self.result)
                self.assertEqual(generate.await_count, 2)

    async def test_permanent_http_errors_fail_immediately(self):
        for status in (400, 401, 403, 404, 422):
            with self.subTest(status=status):
                error = APIStatusError('permanent failure', response=httpx.Response(status, request=self.request), body={})
                with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=error)) as generate:
                    with self.assertRaises(APIStatusError):
                        await self.model._agenerate([])
                self.assertEqual(generate.await_count, 1)

    async def test_network_and_rate_limit_budgets_are_independent(self):
        errors = [APIConnectionError(request=self.request), limited(), APIConnectionError(request=self.request), self.result]
        with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=errors)) as generate, \
                redirect_stdout(io.StringIO()):
            self.assertIs(await self.model._agenerate([]), self.result)
        self.assertEqual(generate.await_count, 4)
        self.assertEqual([round(call.args[0], 4) for call in self.gate.defer.call_args_list], [2, 7.5775, 4])

    def test_negative_retry_count_is_rejected(self):
        with self.assertRaises(ValueError):
            EvaluationChatGroq(model='test-model', api_key='test-key', gate=self.gate, transient_retries=-1)


class UsageMergeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        gate = Mock()
        gate.wait = AsyncMock()
        self.model = EvaluationChatGroq(model='test-model', api_key='test-key', gate=gate)

    def test_null_then_dict_matches_reported_error_without_changing_inputs(self):
        outputs = [
            {'token_usage': {'completion_tokens': 10, 'completion_tokens_details': None}, 'system_fingerprint': 'test-fp'},
            {'token_usage': {'completion_tokens': 20, 'completion_tokens_details': {'reasoning_tokens': 5}}},
        ]
        original = deepcopy(outputs)
        merged = self.model._combine_llm_outputs(outputs)
        self.assertEqual(merged['token_usage'], {'completion_tokens': 30, 'completion_tokens_details': {'reasoning_tokens': 5}})
        self.assertEqual(merged['system_fingerprint'], 'test-fp')
        self.assertEqual(merged['model_name'], 'test-model')
        self.assertEqual(outputs, original)

    def test_dict_then_null_does_not_erase_previous_counters(self):
        merged = self.model._combine_llm_outputs([
            {'token_usage': {'completion_tokens_details': {'reasoning_tokens': 7}}},
            {'token_usage': {'completion_tokens_details': None}},
        ])
        self.assertEqual(merged['token_usage']['completion_tokens_details'], {'reasoning_tokens': 7})

    def test_optional_nested_counters_sum_and_zero_is_preserved(self):
        merged = self.model._combine_llm_outputs([
            {'token_usage': {'prompt_tokens': 1, 'completion_tokens_details': {'reasoning_tokens': None, 'accepted_prediction_tokens': 0}}},
            {'token_usage': {'prompt_tokens': 2, 'completion_tokens_details': {'reasoning_tokens': 3, 'accepted_prediction_tokens': None}}},
            {'token_usage': {'prompt_tokens': 3, 'completion_tokens_details': {'reasoning_tokens': 4}}},
        ])
        self.assertEqual(merged['token_usage'], {'prompt_tokens': 6, 'completion_tokens_details': {
            'reasoning_tokens': 7, 'accepted_prediction_tokens': 0}})

    def test_missing_entire_usage_or_stream_output_is_supported(self):
        merged = self.model._combine_llm_outputs([None, {'token_usage': None}, {}, {'token_usage': {'total_tokens': 8}}])
        self.assertEqual(merged['token_usage'], {'total_tokens': 8})

    async def test_real_langchain_batch_keeps_all_three_generations(self):
        results = [ChatResult(generations=[ChatGeneration(message=AIMessage(content=f'answer-{i}'))],
                              llm_output={'token_usage': {'completion_tokens': i + 1,
                                  'completion_tokens_details': None if i == 0 else {'reasoning_tokens': i}}})
                   for i in range(3)]
        with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=results)) as generate:
            result = await self.model.agenerate([[HumanMessage(content=f'question-{i}')] for i in range(3)])
        self.assertEqual(generate.await_count, 3)
        self.assertEqual([row[0].message.content for row in result.generations], ['answer-0', 'answer-1', 'answer-2'])
        self.assertEqual(result.llm_output['token_usage']['completion_tokens'], 6)
        self.assertEqual(result.llm_output['token_usage']['completion_tokens_details']['reasoning_tokens'], 3)

    @unittest.skipUnless(importlib.util.find_spec('ragas'), 'Install optional eval dependencies for the Ragas batch test.')
    async def test_ragas_bypass_n_batch_handles_mixed_usage_details(self):
        from langchain_core.prompt_values import StringPromptValue
        from ragas.llms import LangchainLLMWrapper

        responses = [ChatResult(generations=[ChatGeneration(message=AIMessage(content='{"question":"test","noncommittal":0}'),
                                                            generation_info={'finish_reason': 'stop'})],
                                llm_output={'token_usage': {'completion_tokens_details': None if i == 0 else {'reasoning_tokens': i}}})
                     for i in range(3)]
        with patch.object(ChatGroq, '_agenerate', new=AsyncMock(side_effect=responses)) as generate:
            result = await LangchainLLMWrapper(self.model, bypass_n=True).agenerate_text(StringPromptValue(text='test'), n=3)
        self.assertEqual(generate.await_count, 3)
        self.assertEqual(len(result.generations), 1)
        self.assertEqual(len(result.generations[0]), 3)
        self.assertEqual(self.model.n, 1)
        self.assertEqual(result.llm_output['token_usage']['completion_tokens_details']['reasoning_tokens'], 3)

if __name__ == '__main__':
    unittest.main()
