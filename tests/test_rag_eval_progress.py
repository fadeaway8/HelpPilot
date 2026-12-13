"""Resume judging after quota exhaustion without repeating saved API work."""
from argparse import Namespace
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import eval_rag
from app.rag.config import RAGSettings
from app.rag.eval_progress import METRICS, MODES, ScoreProgress, atomic_json, load_pipeline


def pipeline():
    row = {'id': 'case-1', 'question': 'question', 'ground_truth': 'reference',
           'answer': 'answer', 'contexts': ['context'], 'retrieval_ms': 10,
           'end_to_end_ms': 20, 'doc_recall_at_k': 1, 'doc_precision_at_k': 1}
    return {mode: [deepcopy(row)] for mode in MODES}


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(self.directory) / 'ragas_progress.json'
        self.records = pipeline()

    def progress(self, records=None, judge='judge', embedding='embed'):
        return ScoreProgress(self.path, self.records if records is None else records,
                             judge_model=judge, embedding_model=embedding)

    def test_valid_scores_are_durable_before_next_call(self):
        progress = self.progress()
        progress.put('baseline', 'case-1', 'context_recall', .5)
        loaded = self.progress()
        self.assertEqual(loaded.completed, 1)
        self.assertEqual(loaded.saved('baseline', 'case-1'), {'context_recall': .5})
        self.assertEqual(loaded.saved('hybrid_rerank', 'case-1'), {})

    def test_answer_context_and_judge_changes_cannot_mix_old_scores(self):
        self.progress()
        for key in ('answer', 'contexts'):
            changed = deepcopy(self.records)
            changed['baseline'][0][key] = ['changed'] if key == 'contexts' else 'changed'
            with self.assertRaisesRegex(ValueError, 'refusing to mix'):
                self.progress(changed)
        with self.assertRaises(ValueError):
            self.progress(judge='new judge')
        with self.assertRaises(ValueError):
            self.progress(embedding='new embedding')

    def test_non_finite_or_unknown_scores_cannot_be_checkpointed(self):
        progress = self.progress()
        for value in (float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                progress.put('baseline', 'case-1', 'faithfulness', value)
        with self.assertRaises(ValueError):
            progress.put('baseline', 'unknown-case', 'faithfulness', 1)
        self.assertEqual(progress.completed, 0)

    def test_failed_replace_preserves_last_saved_checkpoint(self):
        progress = self.progress()
        progress.put('baseline', 'case-1', 'context_recall', 1)
        original = self.path.read_bytes()
        with patch('app.rag.eval_progress.os.replace', side_effect=OSError('disk failure')):
            with self.assertRaises(OSError):
                progress.put('baseline', 'case-1', 'faithfulness', .5)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(progress.completed, 1)
        self.assertEqual(list(self.path.parent.glob('*.tmp')), [])

    def test_saved_corruption_is_rejected(self):
        progress = self.progress()
        progress.data['scores']['baseline']['case-1'] = {'made-up-metric': 1}
        atomic_json(self.path, progress.data)
        with self.assertRaises(ValueError):
            self.progress()

    def test_pipeline_validation_rejects_partial_and_retrieval_only_runs(self):
        path = Path(self.directory) / 'pipeline_records.json'
        atomic_json(path, self.records)
        self.assertEqual(load_pipeline(path), self.records)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            load_pipeline(path, ['case-1', 'case-2'])
        for mode in MODES:
            bad = deepcopy(self.records)
            bad[mode][0]['answer'] = None
            atomic_json(path, bad)
            with self.assertRaisesRegex(ValueError, 'answer'):
                load_pipeline(path)

    def test_modes_must_have_matching_questions_and_reference_answers(self):
        path = Path(self.directory) / 'pipeline_records.json'
        bad = deepcopy(self.records)
        bad['hybrid_rerank'][0]['ground_truth'] = 'different reference'
        atomic_json(path, bad)
        with self.assertRaisesRegex(ValueError, 'differ'):
            load_pipeline(path)


@unittest.skipUnless(importlib.util.find_spec('ragas'), 'Install optional eval dependencies for the Ragas resume test.')
class JudgingTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(self.directory) / 'ragas_progress.json'
        self.records = pipeline()
        self.progress = ScoreProgress(self.path, self.records, judge_model='judge', embedding_model='embed')
        self.evaluate = self.enterContext(patch('ragas.evaluate'))
        self.judge = self.enterContext(patch('app.rag.eval_llm.EvaluationChatGroq'))
        self.enterContext(patch('langchain_huggingface.HuggingFaceEmbeddings'))
        self.enterContext(patch('ragas.llms.LangchainLLMWrapper'))
        self.enterContext(patch('ragas.embeddings.LangchainEmbeddingsWrapper'))

    def score(self, records, progress):
        eval_rag.score_with_ragas(records['baseline'], RAGSettings(embedding_model='embed'), 'judge',
                                  progress=progress, mode='baseline')

    def test_quota_failure_saves_completed_metrics_and_resume_only_runs_missing(self):
        calls = []
        def evaluate(**kwargs):
            name = kwargs['metrics'][0].name
            calls.append(name)
            if name == 'faithfulness':
                raise RuntimeError('simulated quota exhaustion')
            return Mock(scores=[{name: .5}])
        self.evaluate.side_effect = evaluate
        with self.assertRaisesRegex(RuntimeError, 'quota'):
            self.score(deepcopy(self.records), self.progress)
        self.assertEqual(calls, list(METRICS[:3]))
        self.assertEqual(self.progress.completed, 2)
        resumed = ScoreProgress(self.path, self.records, judge_model='judge', embedding_model='embed')
        calls.clear()
        def success(**kwargs):
            name = kwargs['metrics'][0].name
            calls.append(name)
            return Mock(scores=[{name: .75}])
        self.evaluate.side_effect = success
        rows = deepcopy(self.records)
        self.score(rows, resumed)
        self.assertEqual(calls, list(METRICS[2:]))
        self.assertEqual(rows['baseline'][0]['ragas'], dict(zip(METRICS, [.5, .5, .75, .75])))
        self.assertEqual(resumed.completed, 4)

    def test_completed_mode_makes_no_model_or_metric_calls(self):
        for name in METRICS:
            self.progress.put('baseline', 'case-1', name, .5)
        self.score(deepcopy(self.records), self.progress)
        self.judge.assert_not_called()
        self.evaluate.assert_not_called()

    def test_nan_is_not_saved_as_a_success(self):
        self.evaluate.return_value = Mock(scores=[{'context_recall': float('nan')}])
        with self.assertRaisesRegex(RuntimeError, 'non-finite'):
            self.score(deepcopy(self.records), self.progress)
        self.assertEqual(self.progress.completed, 0)


class ResumeCommandTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(importlib.util.find_spec('ragas'), 'Install optional eval dependencies for the resume integration test.')
    async def test_full_resume_flow_preserves_answers_and_reports_only_after_all_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / 'pipeline_records.json'
            atomic_json(path, pipeline())
            original = path.read_bytes()
            args = Namespace(output=output, resume=True, limit=None, dataset=None, retrieval_only=False,
                             request_interval=0, rate_limit_retries=0, judge_workers=1, judge_timeout=300)
            names = []
            fail = [True]
            def evaluate(**kwargs):
                name = kwargs['metrics'][0].name
                names.append(name)
                if fail[0] and name == 'faithfulness':
                    raise RuntimeError('simulated quota failure')
                return Mock(scores=[{name: .5}])
            with patch('ragas.evaluate', side_effect=evaluate), \
                    patch('app.rag.eval_llm.EvaluationChatGroq'), \
                    patch('langchain_huggingface.HuggingFaceEmbeddings'), \
                    patch('ragas.llms.LangchainLLMWrapper'), \
                    patch('ragas.embeddings.LangchainEmbeddingsWrapper'), \
                    patch.object(eval_rag.config, 'GROQ_API_KEY', 'test-key'), \
                    patch.object(eval_rag, 'open_checkpointer') as database:
                with self.assertRaisesRegex(RuntimeError, 'quota'):
                    await eval_rag.main(args)
                self.assertFalse((output / 'report.md').exists())
                saved = json.loads((output / 'ragas_progress.json').read_text(encoding='utf-8'))
                self.assertEqual(len(saved['scores']['baseline']['case-1']), 2)
                fail[0] = False
                names.clear()
                await eval_rag.main(args)
                database.assert_not_called()
            self.assertEqual(names, list(METRICS[2:]) + list(METRICS))
            self.assertEqual(path.read_bytes(), original)
            report = json.loads((output / 'results.json').read_text(encoding='utf-8'))
            self.assertEqual(report['summary']['baseline']['faithfulness'], .5)
            self.assertEqual(report['summary']['hybrid_rerank']['answer_relevancy'], .5)
            self.assertTrue(report['metadata']['legacy_pipeline_import'])

    async def test_legacy_saved_answers_resume_without_generation_or_database(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            atomic_json(output / 'pipeline_records.json', pipeline())
            args = Namespace(output=output, resume=True, limit=None, dataset=None, retrieval_only=False)
            with patch.object(eval_rag, 'finish_evaluation', new=AsyncMock()) as finish, \
                    patch.object(eval_rag, 'open_checkpointer') as database, \
                    patch.object(eval_rag, 'run_pipeline') as generation, \
                    patch.object(eval_rag.config, 'GROQ_API_KEY', 'test-key'):
                await eval_rag.main(args)
            database.assert_not_called()
            generation.assert_not_called()
            metadata = finish.call_args.args[2]
            self.assertTrue(metadata['legacy_pipeline_import'])
            self.assertIsNone(metadata['generator_model'])
            self.assertIsNone(metadata['index'])
            self.assertEqual(len(finish.call_args.args[1]['baseline']), 1)

    async def test_completed_report_resume_does_not_call_judge(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / 'report.md').write_text('done', encoding='utf-8')
            with patch.object(eval_rag, 'resume_judging', new=AsyncMock()) as judging:
                await eval_rag.main(Namespace(output=output, resume=True))
            judging.assert_not_called()


if __name__ == '__main__':
    unittest.main()
