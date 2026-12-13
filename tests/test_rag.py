"""Hybrid retrieval correctness without network/model downloads."""
import asyncio
from contextlib import asynccontextmanager
import json
import importlib.util
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from app.rag.config import RAGSettings
from app.rag.ingest import prepare_chunks, vector_literal
from app.rag.retriever import PostgresRetriever, HYBRID_RRF_SQL, VECTOR_SQL
from app.rag.text import chunk_text, tokenize
from eval_rag import load_cases, percentile, retrieval_diagnostics, run_pipeline, write_reports, score_with_ragas, METRICS
from helppilot.kb_docs import KB_DOCS


class TextTests(unittest.TestCase):
    def test_tokenizer_preserves_identifiers_and_segments_chinese(self):
        tokens = tokenize('SKU-9021 定制耳机 USB-C')
        self.assertIn('sku-9021', tokens)
        self.assertIn('9021', tokens)
        self.assertIn('usb-c', tokens)
        self.assertIn('耳机', tokens)
        self.assertEqual(tokenize('!!!'), [])

    def test_chinese_and_long_sentences_have_bounded_chunks(self):
        chunks = chunk_text('退款要多久？请耐心等待。' + 'a' * 900, max_chars=20)
        self.assertTrue(all(len(c) <= 20 for c in chunks))
        self.assertEqual(''.join(chunks).replace(' ', ''), '退款要多久？请耐心等待。' + 'a' * 900)

    def test_ingestion_rejects_empty_corpus_and_duplicates(self):
        with self.assertRaises(ValueError):
            prepare_chunks([])
        doc = {'id': 'a', 'title': 'Policy', 'text': 'Refund policy.'}
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            prepare_chunks([doc, doc])

    def test_term_counts_and_lengths_agree(self):
        rows = prepare_chunks(KB_DOCS)
        self.assertEqual(len({r['id'] for r in rows}), len(rows))
        for row in rows:
            self.assertEqual(sum(row['term_counts'].values()), row['token_count'])
            self.assertEqual(row['content_segmented'].split(), tokenize(row['content']))

    def test_invalid_embeddings_fail_before_sql(self):
        for vector in ([0, 0], [1], [float('nan'), 1], [1, float('inf')]):
            with self.assertRaises(ValueError):
                vector_literal(vector, 2)

    def test_settings_reject_invalid_limits(self):
        for kwargs in ({'top_k': 21, 'recall_k': 20}, {'embedding_dim': 2048},
                       {'bm25_b': 2}, {'bm25_k1': float('nan')}, {'timeout': 0}):
            with self.assertRaises(ValueError):
                RAGSettings(**kwargs)
        with self.assertRaises(ValueError):
            RAGSettings(backend='postgres').use_postgres(None)


class Cursor:
    def __init__(self, rows):
        self.rows = rows

    async def fetchone(self):
        return self.rows[0] if self.rows else None

    async def fetchall(self):
        return self.rows


class FakePool:
    def __init__(self, settings, rows):
        self.settings, self.rows = settings, rows
        self.calls = []
        self.manifest = {'embedding_model': settings.embedding_model, 'embedding_dim': settings.embedding_dim,
                         'document_count': 3}

    @asynccontextmanager
    async def connection(self):
        yield self

    @asynccontextmanager
    async def transaction(self):
        yield self

    async def execute(self, query, params=None):
        self.calls.append((query, params))
        if 'FROM knowledge_index WHERE singleton' in query:
            return Cursor([self.manifest] if self.manifest else [])
        return Cursor(self.rows)


class FakeModels:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(('embed', threading.get_ident()))
        return [[1, 0] for _ in texts]

    def rerank(self, query, texts):
        self.calls.append(('rerank', threading.get_ident()))
        return [0.1, 0.9, 0.2][:len(texts)]


class RetrieverTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.settings = RAGSettings(embedding_dim=2, top_k=2, recall_k=3)
        self.rows = [{'id': f'{i}::0', 'doc_id': str(i), 'content': f'Policy {i}',
                      'metadata': {'title': f'Title {i}'}, 'rrf_score': 0.03 - i * 0.001,
                      'bm25_score': 1.0} for i in range(3)]
        self.pool = FakePool(self.settings, self.rows)
        self.models = FakeModels()
        self.retriever = PostgresRetriever(self.pool, self.settings, self.models)

    async def test_rerank_changes_order_and_keeps_citations(self):
        results = await self.retriever.retrieve('refund')
        self.assertEqual([r['doc_id'] for r in results], ['1', '2'])
        self.assertEqual(results[0]['text'], 'Policy 1')
        self.assertEqual(results[0]['score'], 0.9)
        self.assertEqual([name for name, _ in self.models.calls], ['embed', 'rerank'])
        self.assertTrue(all(tid != threading.get_ident() for _, tid in self.models.calls))

    async def test_baseline_does_not_rerank_or_run_hybrid_sql(self):
        await self.retriever.retrieve('refund', mode='baseline')
        self.assertEqual([name for name, _ in self.models.calls], ['embed'])
        queries = [q for q, _ in self.pool.calls]
        self.assertIn(VECTOR_SQL, queries)
        self.assertNotIn(HYBRID_RRF_SQL, queries)

    async def test_single_hybrid_query_has_or_terms_and_configured_limits(self):
        await self.retriever.retrieve('SKU-9021 耳机', mode='hybrid')
        params = [p for q, p in self.pool.calls if q == HYBRID_RRF_SQL][0]
        self.assertIn(' | ', params['tsquery'])
        self.assertIn('sku-9021', params['terms'])
        self.assertEqual(params['recall_k'], 3)

    async def test_empty_candidates_do_not_call_reranker(self):
        self.pool.rows = []
        self.assertEqual(await self.retriever.retrieve('refund'), [])
        self.assertEqual([name for name, _ in self.models.calls], ['embed'])

    async def test_model_mismatch_and_empty_index_are_actionable(self):
        self.pool.manifest['embedding_model'] = 'another-model'
        with self.assertRaisesRegex(ValueError, 'different embedding'):
            await self.retriever.retrieve('refund')
        self.pool.manifest = None
        with self.assertRaisesRegex(RuntimeError, 'app.rag.ingest'):
            await self.retriever.retrieve('refund')

    async def test_invalid_rerank_scores_are_rejected(self):
        with patch.object(self.models, 'rerank', return_value=[float('nan')] * 3):
            with self.assertRaisesRegex(ValueError, 'finite score'):
                await self.retriever.retrieve('refund')

    async def test_worker_bridge_and_event_loop_deadlock_guard(self):
        with self.assertRaisesRegex(RuntimeError, 'worker thread'):
            self.retriever.retrieve_from_thread('refund')
        results = await asyncio.to_thread(self.retriever.retrieve_from_thread, 'refund')
        self.assertEqual(results[0]['doc_id'], '1')

    async def test_cancelled_inference_keeps_concurrency_slot(self):
        gate, started = threading.Event(), threading.Event()
        def slow():
            started.set()
            gate.wait(5)
            return 1
        self.retriever._slots = asyncio.Semaphore(1)
        task = asyncio.create_task(self.retriever._inference(slow))
        try:
            await asyncio.to_thread(started.wait, 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(self.retriever._slots.locked())
        finally:
            gate.set()
        for _ in range(100):
            if not self.retriever._slots.locked():
                break
            await asyncio.sleep(0.01)
        self.assertFalse(self.retriever._slots.locked())

    async def test_graph_injects_postgres_policy_tool_into_worker_solver(self):
        from langchain_core.messages import AIMessage
        from langgraph.checkpoint.memory import InMemorySaver
        from helppilot import graph, tools
        from unittest.mock import MagicMock

        triage = MagicMock()
        triage.invoke.return_value = AIMessage(content='{"route":"answer_directly"}')
        solver = MagicMock()
        solver.bind_tools.return_value = solver
        solver.invoke.side_effect = [
            AIMessage(content='', tool_calls=[{'id': 'call-1', 'name': 'check_refund_policy', 'args': {'query': 'refund'}}]),
            AIMessage(content='See [1] for the policy.'),
        ]
        reviewer = MagicMock()
        reviewer.invoke.return_value = AIMessage(content='{"approved":true,"grounded":true,"cited":true}')
        with patch.object(graph, '_llm', side_effect=[triage, solver, reviewer]), \
                patch.object(graph, '_customer_context', return_value='test'), \
                patch.object(tools, '_log'), patch.object(graph.db, 'save_response'), \
                patch.object(tools, 'send_reply'), patch.object(tools.rag, 'retrieve') as legacy:
            compiled = graph.build_graph(InMemorySaver(), retriever=self.retriever)
            state = await compiled.ainvoke(graph._fresh_turn_state('refund?', 'customer', 'test'),
                                          {'configurable': {'thread_id': 'test'}})
        legacy.assert_not_called()
        self.assertEqual(state['retrieved'][0]['doc_id'], '1')
        self.assertIn('1', state['citations'])


class EvaluationTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(importlib.util.find_spec('ragas'), 'Install optional eval dependencies for the Ragas adapter test.')
    def test_ragas_adapter_uses_correct_metric_names_and_explicit_providers(self):
        from unittest.mock import MagicMock
        records = [{'id': 'case', 'question': 'question', 'answer': 'answer',
                    'contexts': ['context'], 'ground_truth': 'reference'}]
        with patch('ragas.evaluate') as evaluate, patch('app.rag.eval_llm.EvaluationChatGroq') as judge, \
                patch('langchain_huggingface.HuggingFaceEmbeddings'), \
                patch('ragas.llms.LangchainLLMWrapper') as llm_wrapper, patch('ragas.embeddings.LangchainEmbeddingsWrapper'):
            evaluate.return_value = MagicMock(scores=[{metric: 0.5 for metric in METRICS}])
            score_with_ragas(records, RAGSettings(), 'test-judge', timeout=3600, max_rate_limit_wait=900)
        self.assertEqual({m.name for m in evaluate.call_args.kwargs['metrics']}, set(METRICS))
        self.assertIn('llm', evaluate.call_args.kwargs)
        self.assertIn('embeddings', evaluate.call_args.kwargs)
        self.assertTrue(llm_wrapper.call_args.kwargs['bypass_n'])
        self.assertTrue(evaluate.call_args.kwargs['raise_exceptions'])
        self.assertFalse(evaluate.call_args.kwargs['allow_nest_asyncio'])
        self.assertEqual(evaluate.call_args.kwargs['run_config'].max_workers, 1)
        self.assertEqual(evaluate.call_args.kwargs['run_config'].max_retries, 1)
        self.assertEqual(judge.call_args.kwargs['rate_limit_retries'], 6)
        self.assertEqual(judge.call_args.kwargs['max_rate_limit_wait'], 900)
        self.assertEqual(judge.call_args.kwargs['timeout'], 60)
        self.assertEqual(evaluate.call_args.kwargs['run_config'].timeout, 3600)
        self.assertEqual(records[0]['ragas']['context_precision'], 0.5)

    def test_cases_are_grounded_in_existing_documents(self):
        cases = load_cases()
        self.assertEqual(len(cases), 24)
        self.assertEqual({c['category'] for c in cases}, {'semantic', 'exact'})
        known = {d['id'] for d in KB_DOCS}
        self.assertTrue(all(set(c['reference_doc_ids']) <= known for c in cases))

    def test_p95_uses_linear_interpolation(self):
        self.assertEqual(percentile([0, 100]), 95)

    def test_diagnostic_recall_deduplicates_doc_ids(self):
        result = retrieval_diagnostics([{'doc_id': 'a'}, {'doc_id': 'a'}, {'doc_id': 'c'}], ['a', 'b'])
        self.assertEqual(result['doc_recall_at_k'], 0.5)
        self.assertAlmostEqual(result['doc_precision_at_k'], 2 / 3)

    async def test_retrieval_only_never_generates_a_fake_answer(self):
        class Retriever:
            async def retrieve(self, query, *, mode):
                return [{'doc_id': 'policy', 'text': 'Actual policy'}]
        result = await run_pipeline('question', 'baseline', retriever=Retriever())
        self.assertIsNone(result['answer'])
        self.assertEqual(result['contexts'], ['Actual policy'])

    def test_report_distinguishes_unrun_ragas_metrics(self):
        row = {'retrieval_ms': 12, 'end_to_end_ms': 15, 'doc_recall_at_k': 1, 'doc_precision_at_k': 1}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            report = write_reports(output, {'baseline': [row], 'hybrid_rerank': [row]},
                                   {'created_at': 'test', 'retrieval_only': True})
            self.assertIn('Ragas was NOT run', report)
            self.assertIn('not run', report)
            payload = json.loads((output / 'results.json').read_text(encoding='utf-8'))
            self.assertIsNone(payload['summary']['baseline']['faithfulness'])


if __name__ == '__main__':
    unittest.main()
