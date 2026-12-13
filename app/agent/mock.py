"""Deterministic async model nodes for infrastructure benchmarks, without RAG.

Only model-facing nodes are replaced. Checkpoints, thread guards, persistence,
approval interrupts, refund workers and the execution ledger remain real.
"""
import asyncio

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk


class BenchmarkChatModel(BaseChatModel):
    first_token_ms: float = 150
    interval_ms: float = 30

    @property
    def _llm_type(self):
        return 'helppilot-benchmark-mock'

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError('BenchmarkChatModel is async streaming only.')

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        tokens = ['Mock ', 'reply: ', 'this ', 'stream ', 'measures ', 'the ',
                  'backend ', 'without ', 'external ', 'model ', 'or ', 'retrieval.']
        for index, token in enumerate(tokens):
            await asyncio.sleep((self.first_token_ms if index == 0 else self.interval_ms) / 1000)
            yield ChatGenerationChunk(message=AIMessageChunk(content=token))


def mock_nodes(settings):
    model = BenchmarkChatModel(first_token_ms=settings.mock_ttft_ms, interval_ms=settings.mock_token_interval_ms)

    async def triage(state):
        return {'route': 'answer_directly', 'triage_reason': 'Infrastructure benchmark mock'}

    async def solver(state):
        parts = []
        async for chunk in model.astream([HumanMessage(content=state['query'])]):
            parts.append(chunk.content)
        return {'proposed_response': ''.join(parts), 'proposed_action': None, 'citations': [], 'retrieved': []}

    async def reviewer(state):
        return {'review': {'approved': True, 'reason': 'Benchmark mock; no quality evaluation'}, 'reviewer_feedback': ''}

    return triage, solver, reviewer
