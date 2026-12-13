"""Compare pgvector Top-k and BM25/vector/RRF/rerank with real Ragas metrics.

python eval_rag.py --limit 2             # paid LLM smoke test
python eval_rag.py --retrieval-only      # no LLM, document-ID diagnostics only
python eval_rag.py                      # all 24 cases, both modes
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from time import perf_counter

from app.core.config import BackendSettings
from app.core.persistence import open_checkpointer, selector_loop_factory
from app.rag.config import RAGSettings
from app.rag.eval_dataset import TEST_CASES
from app.rag.retriever import PostgresRetriever
from app.rag.schema import ensure_schema, validate_index
from app.rag.eval_progress import ScoreProgress, atomic_json, fingerprint, load_pipeline
from helppilot import config

MODES = ('baseline', 'hybrid_rerank')
METRICS = ('context_recall', 'context_precision', 'faithfulness', 'answer_relevancy')


def load_cases(path=None, limit=None):
    cases = json.loads(path.read_text(encoding='utf-8')) if path else TEST_CASES
    if not isinstance(cases, list) or not cases:
        raise ValueError('Dataset must be a nonempty JSON array.')
    ids = set()
    for case in cases:
        for key in ('id', 'question', 'ground_truth'):
            if not isinstance(case.get(key), str) or not case[key].strip():
                raise ValueError(f'Every case needs a nonempty {key}.')
        if case['id'] in ids:
            raise ValueError(f"Duplicate test id: {case['id']}")
        ids.add(case['id'])
        refs = case.get('reference_doc_ids', [])
        if not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs):
            raise ValueError('reference_doc_ids must be a list of document IDs.')
    if limit is not None and limit < 1:
        raise ValueError('--limit must be positive.')
    return cases[:limit] if limit else cases


def percentile(values, p=95):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * p / 100
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def retrieval_diagnostics(passages, reference_doc_ids):
    if not reference_doc_ids:
        return {'doc_recall_at_k': None, 'doc_precision_at_k': None}
    relevant = set(reference_doc_ids)
    found = {row['doc_id'] for row in passages}
    return {
        'doc_recall_at_k': len(found & relevant) / len(relevant),
        'doc_precision_at_k': sum(row['doc_id'] in relevant for row in passages) / len(passages) if passages else 0.0,
    }


async def run_pipeline(question, mode, *, retriever, generator=None):
    started = perf_counter()
    passages = await retriever.retrieve(question, mode=mode)
    retrieval_ms = (perf_counter() - started) * 1000
    contexts = [row['text'] for row in passages]
    answer = None
    if generator is not None:
        from langchain_core.messages import HumanMessage, SystemMessage
        context = '\n\n'.join(f"[{row['doc_id']}] {row['text']}" for row in passages)
        response = await generator.ainvoke([
            SystemMessage(content='You are HelpPilot. Answer only from the supplied passages, '
                          'cite [doc-id], and use the language of the question. If evidence is missing, '
                          'say you do not know. Never invent an order status or perform actions.'),
            HumanMessage(content=f'PASSAGES:\n{context}\n\nQUESTION:\n{question}'),
        ])
        answer = response.content if isinstance(response.content, str) else str(response.content)
    return {'answer': answer, 'contexts': contexts, 'passages': passages,
            'retrieval_ms': retrieval_ms, 'end_to_end_ms': (perf_counter() - started) * 1000}


def score_with_ragas(records, settings, judge_model, *, workers=1, timeout=300, gate=None, rate_limit_retries=6,
                     progress=None, mode=None, max_rate_limit_wait=120):
    # Optional imports keep the service and retrieval-only checks independent of
    # Ragas. Explicit judge + embeddings prevent accidental OpenAI defaults.
    from datasets import Dataset
    from app.rag.eval_llm import EvaluationChatGroq, RequestGate
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import LLMContextRecall, LLMContextPrecisionWithReference, Faithfulness, ResponseRelevancy
    from ragas.run_config import RunConfig

    metrics = [LLMContextRecall(), LLMContextPrecisionWithReference(name='context_precision'), Faithfulness(), ResponseRelevancy()]
    # Resume scores before loading models. A completed run makes no API calls.
    if progress is not None:
        for row in records:
            row['ragas'] = progress.saved(mode, row['id'])
        if all(set(row['ragas']) == set(METRICS) for row in records):
            return
    providers = dict(
        # Groq only accepts n=1. Ragas answer relevancy requests n=3; fan out
        # separate prompts instead of mutating ChatGroq.n to an invalid value.
        # Keep each HTTP attempt shorter than the overall metric deadline so
        # transient timeouts have room to recover within --judge-timeout.
        llm=LangchainLLMWrapper(EvaluationChatGroq(
            model=judge_model, api_key=config.GROQ_API_KEY, temperature=0, timeout=min(timeout, 60),
            gate=gate if gate is not None else RequestGate(), rate_limit_retries=rate_limit_retries,
            max_rate_limit_wait=max_rate_limit_wait), bypass_n=True),
        embeddings=LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(
            model_name=settings.embedding_model, encode_kwargs={'normalize_embeddings': True})),
        # Provider 429 retries are handled above, honoring Retry-After. Avoid
        # multiplying those attempts with Ragas' generic short retry loop.
        run_config=RunConfig(max_workers=workers, timeout=timeout, max_retries=1),
        raise_exceptions=True, allow_nest_asyncio=False,
    )
    def dataset(rows):
        return Dataset.from_list([
            {'question': r['question'], 'answer': r['answer'], 'contexts': r['contexts'], 'ground_truth': r['ground_truth']}
            for r in rows
        ])

    if progress is not None:
        # Only one sample/metric is submitted at a time. On quota exhaustion
        # there is no backlog of unstarted Ragas coroutines, and every completed
        # value is durable before another paid metric is requested.
        for row in records:
            for metric in metrics:
                if metric.name in row['ragas']:
                    continue
                print(f"Ragas {mode} {row['id']} {metric.name} (saved {progress.completed} scores)", flush=True)
                result = evaluate(dataset=dataset([row]), metrics=[metric], show_progress=False, **providers)
                if len(result.scores) != 1:
                    raise RuntimeError('Ragas returned an unexpected number of rows.')
                value = float(result.scores[0][metric.name])
                if not math.isfinite(value):
                    raise RuntimeError(f"Ragas produced a non-finite {metric.name} for {row['id']}; no success report written.")
                progress.put(mode, row['id'], metric.name, value)
                row['ragas'][metric.name] = value
        return

    result = evaluate(dataset=dataset(records), metrics=metrics, **providers)
    scores = result.scores
    if len(scores) != len(records):
        raise RuntimeError('Ragas returned an unexpected number of rows.')
    for record, score in zip(records, scores):
        record['ragas'] = {}
        for metric in METRICS:
            value = float(score[metric])
            if not math.isfinite(value):
                raise RuntimeError(f"Ragas produced a non-finite {metric} for {record['id']}; no success report written.")
            record['ragas'][metric] = value


def summarize(records):
    def mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None
    return {
        'samples': len(records),
        'retrieval_p95_ms': percentile([r['retrieval_ms'] for r in records]),
        'end_to_end_p95_ms': percentile([r['end_to_end_ms'] for r in records]),
        **{metric: mean([r.get('ragas', {}).get(metric) for r in records]) for metric in METRICS},
        **{metric: mean([r[metric] for r in records]) for metric in ('doc_recall_at_k', 'doc_precision_at_k')},
    }


def write_reports(output, records, metadata):
    output.mkdir(parents=True, exist_ok=True)
    summaries = {mode: summarize(rows) for mode, rows in records.items()}
    payload = {'metadata': metadata, 'summary': summaries, 'records': records}
    (output / 'results.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    lines = ['# HelpPilot RAG evaluation', '',
             f"Run: {metadata['created_at']}; samples per mode: {len(next(iter(records.values())))}.",
             'Retrieval-only diagnostics; Ragas was NOT run.' if metadata['retrieval_only'] else 'Metrics measured by Ragas 0.3.9.', '',
             '| Metric | Baseline (vector) | Hybrid + rerank |', '|---|---:|---:|']
    labels = {**{key: key for key in METRICS}, 'doc_recall_at_k': 'Document recall@k (diagnostic)',
              'doc_precision_at_k': 'Passage precision@k by doc ID (diagnostic)',
              'retrieval_p95_ms': 'Retrieval P95 (ms, embedding + DB + optional rerank)',
              'end_to_end_p95_ms': 'End-to-end P95 (ms, includes generation when enabled)'}
    for key, label in labels.items():
        values = [summaries[mode][key] for mode in MODES]
        cells = ['not run' if value is None else f'{value:.4f}' for value in values]
        lines.append(f'| {label} | {cells[0]} | {cells[1]} |')
    comparison_note = ('Both modes reuse saved questions, references, answers and contexts with the same current judge.'
                       if metadata.get('legacy_pipeline_import') else
                       'Warm-up runs are excluded. Both modes use the same corpus, embedder, generator, judge and k.')
    lines.extend(['', comparison_note,
                  'End-to-end timings include configured API pacing and retries; retrieval timings do not.',
                  'Small demo-corpus timings are not production capacity claims. Raw contexts, answers and per-case scores are in results.json.', ''])
    if metadata.get('legacy_pipeline_import'):
        lines.extend(['Imported saved answers from an older run. Original generator/model/index metadata was not recorded; '
                      'the current run does not claim to verify that generation provenance.', ''])
    report = '\n'.join(lines)
    (output / 'report.md').write_text(report, encoding='utf-8')
    return report


async def main(args):
    if (args.output / 'results.json').exists() or (args.output / 'report.md').exists():
        if args.resume and (args.output / 'report.md').exists():
            print('This evaluation is already complete; no API calls made.')
            print((args.output / 'report.md').read_text(encoding='utf-8'))
            return
        raise ValueError('Output already contains a completed report. Choose a new --output directory to preserve prior results.')
    settings = RAGSettings()
    if args.resume:
        await resume_judging(args, settings)
        return
    if any((args.output / name).exists() for name in ('pipeline_records.json', 'run_metadata.json', 'ragas_progress.json')):
        raise ValueError('Saved answers already exist. Use --resume with this output directory, or choose a new one.')
    cases = load_cases(args.dataset, args.limit)
    backend = BackendSettings()
    if not backend.db_uri:
        raise ValueError('Set DB_URI to the indexed pgvector PostgreSQL database.')
    generator_model = os.getenv('RAG_EVAL_GENERATOR_MODEL', config.SOLVER_MODEL)
    judge_model = os.getenv('RAG_EVAL_JUDGE_MODEL', config.REVIEWER_MODEL)
    generator = None
    gate = None
    if not args.retrieval_only:
        if not config.GROQ_API_KEY:
            raise ValueError('Set GROQ_API_KEY for generation and Ragas judging, or use --retrieval-only.')
        try:
            import ragas  # noqa: F401
            import langchain_huggingface  # noqa: F401
            import datasets  # noqa: F401
        except ImportError as error:
            raise RuntimeError('Install requirements-eval.txt before full evaluation.') from error
        from app.rag.eval_llm import EvaluationChatGroq, RequestGate
        gate = RequestGate(args.request_interval)
        generator = EvaluationChatGroq(model=generator_model, api_key=config.GROQ_API_KEY, temperature=0,
                                       timeout=min(args.judge_timeout, 60), gate=gate,
                                       rate_limit_retries=args.rate_limit_retries,
                                       max_rate_limit_wait=getattr(args, 'max_rate_limit_wait', 120))
    records = {mode: [] for mode in MODES}
    async with open_checkpointer(backend) as (_, pool):
        await ensure_schema(pool, settings)
        await validate_index(pool, settings)
        async with pool.connection() as conn:
            cur = await conn.execute('SELECT * FROM knowledge_index WHERE singleton')
            manifest = dict(await cur.fetchone())
            cur = await conn.execute('SELECT DISTINCT doc_id FROM knowledge_chunks')
            known_ids = {r['doc_id'] for r in await cur.fetchall()}
        missing = {doc_id for c in cases for doc_id in c.get('reference_doc_ids', [])} - known_ids
        if missing:
            raise ValueError(f'Dataset references documents absent from the index: {sorted(missing)}')
        metadata = {'created_at': datetime.now(timezone.utc).isoformat(), 'retrieval_only': args.retrieval_only,
                    'settings': asdict(settings), 'generator_model': generator_model if generator else None,
                    'judge_model': judge_model if generator else None, 'judge_embedding_model': settings.embedding_model,
                    'index': {**manifest, 'updated_at': manifest['updated_at'].isoformat()},
                    'dataset_sha256': fingerprint(cases), 'expected_case_ids': [case['id'] for case in cases],
                    'pipeline_complete': False}
        atomic_json(args.output / 'run_metadata.json', metadata)
        retriever = PostgresRetriever(pool, settings)
        # Load both models and warm both database paths before timing samples.
        for mode in MODES:
            await retriever.retrieve(cases[0]['question'], mode=mode)
        # Alternate order to reduce systematic warm-cache/provider bias.
        for index, case in enumerate(cases):
            for mode in MODES if index % 2 == 0 else reversed(MODES):
                row = await run_pipeline(case['question'], mode, retriever=retriever, generator=generator)
                row.update(retrieval_diagnostics(row['passages'], case.get('reference_doc_ids', [])))
                records[mode].append({**case, **row})
                atomic_json(args.output / 'pipeline_records.json', records)
                print(f"[{index + 1}/{len(cases)}] {mode}: {row['retrieval_ms']:.1f} ms")
        async with pool.connection() as conn:
            cur = await conn.execute('SELECT * FROM knowledge_index WHERE singleton')
            if dict(await cur.fetchone()) != manifest:
                raise RuntimeError('Knowledge index changed during evaluation; rerun on a stable corpus.')
    metadata['pipeline_complete'] = True
    atomic_json(args.output / 'run_metadata.json', metadata)
    await finish_evaluation(args, records, metadata, settings, judge_model, gate=gate)


async def resume_judging(args, settings):
    """Reuse saved answers; no retrieval, generation, or database connection."""
    if args.limit is not None or args.dataset is not None or args.retrieval_only:
        raise ValueError('--resume uses the saved case list; omit --limit, --dataset and --retrieval-only.')
    source = args.output / 'pipeline_records.json'
    if not source.exists():
        raise ValueError('No pipeline_records.json in this output directory to resume.')
    meta_path = args.output / 'run_metadata.json'
    metadata = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else None
    if metadata is not None and not metadata.get('pipeline_complete', False):
        raise ValueError('Answer generation was not completed and validated; --resume supports the judging phase only.')
    records = load_pipeline(source, metadata.get('expected_case_ids') if metadata else None)
    judge_model = os.getenv('RAG_EVAL_JUDGE_MODEL', config.REVIEWER_MODEL)
    if metadata is None:
        # Old runs saved answers but no model/index manifest. Do not invent
        # provenance from today's .env or re-label old retrieval timings.
        metadata = {'created_at': datetime.now(timezone.utc).isoformat(), 'retrieval_only': False,
                    'settings': None, 'generator_model': None, 'index': None,
                    'legacy_pipeline_import': True, 'generation_provenance': 'not recorded by the original script',
                    'judge_model': judge_model, 'judge_embedding_model': settings.embedding_model,
                    'expected_case_ids': [row['id'] for row in records[MODES[0]]], 'pipeline_complete': True,
                    'dataset_sha256': fingerprint([{key: r[key] for key in ('id', 'question', 'ground_truth')}
                                                   for r in records[MODES[0]]])}
        atomic_json(meta_path, metadata)
    if metadata['judge_model'] != judge_model or metadata['judge_embedding_model'] != settings.embedding_model:
        raise ValueError('Resume must use the original judge and judge embedding model. Restore the matching configuration.')
    if not config.GROQ_API_KEY:
        raise ValueError('Set GROQ_API_KEY before resuming Ragas judging.')
    print(f"Resuming saved answers: {len(records[MODES[0]])} cases per mode; generation is skipped.", flush=True)
    await finish_evaluation(args, records, metadata, settings, judge_model)


async def finish_evaluation(args, records, metadata, settings, judge_model, *, gate=None):
    if not metadata['retrieval_only']:
        from app.rag.eval_llm import RequestGate
        progress = ScoreProgress(args.output / 'ragas_progress.json', records,
                                 judge_model=judge_model, embedding_model=settings.embedding_model)
        gate = gate if gate is not None else RequestGate(args.request_interval)
        print(f'Ragas progress: {progress.completed}/{sum(len(rows) for rows in records.values()) * len(METRICS)} metrics saved.', flush=True)
        try:
            for mode in MODES:
                await asyncio.to_thread(score_with_ragas, records[mode], settings, judge_model,
                                        workers=args.judge_workers, timeout=args.judge_timeout,
                                        gate=gate, rate_limit_retries=args.rate_limit_retries,
                                        progress=progress, mode=mode,
                                        max_rate_limit_wait=getattr(args, 'max_rate_limit_wait', 120))
        except Exception:
            print(f'Judging stopped; {progress.completed} scores saved. After resolving the error, resume with:\n'
                  f'uv run --extra eval python eval_rag.py --resume --output "{args.output}" '
                  f'--judge-workers {args.judge_workers} --request-interval {args.request_interval} '
                  f'--max-rate-limit-wait {getattr(args, "max_rate_limit_wait", 120)} '
                  f'--judge-timeout {args.judge_timeout}', flush=True)
            raise
        if any(set(row.get('ragas', {})) != set(METRICS) for rows in records.values() for row in rows):
            raise RuntimeError('Evaluation is incomplete; refusing to write a completed report.')
    metadata = {**metadata, 'finished_at': datetime.now(timezone.utc).isoformat(),
                'api_pacing': {'request_interval': args.request_interval, 'rate_limit_retries': args.rate_limit_retries,
                               'judge_workers': args.judge_workers, 'judge_timeout': args.judge_timeout,
                               'max_rate_limit_wait': getattr(args, 'max_rate_limit_wait', 120)}}
    print(write_reports(args.output, records, metadata))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, help='JSON list of id/question/ground_truth/reference_doc_ids.')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--retrieval-only', action='store_true', help='No LLM/Ragas calls; document-ID diagnostics only.')
    parser.add_argument('--output', type=Path, default=Path('output/rag_eval'))
    parser.add_argument('--resume', action='store_true', help='Resume missing Ragas scores from saved answers in --output; skip generation.')
    parser.add_argument('--judge-workers', type=int, default=1)
    parser.add_argument('--judge-timeout', type=float, default=300)
    parser.add_argument('--request-interval', type=float, default=15,
                        help='Minimum seconds between LLM requests, shared by generation and judging (default: 15).')
    parser.add_argument('--rate-limit-retries', type=int, default=6,
                        help='Maximum retries per LLM request on HTTP 429 (default: 6).')
    parser.add_argument('--max-rate-limit-wait', type=float, default=120,
                        help='Maximum seconds to wait for each HTTP 429 cooldown (default: 120). Increase --judge-timeout for longer waits.')
    args = parser.parse_args()
    if args.judge_workers < 1 or not math.isfinite(args.judge_timeout) or args.judge_timeout <= 0:
        parser.error('Judge worker count and timeout must be positive.')
    if not math.isfinite(args.request_interval) or args.request_interval < 0 or args.rate_limit_retries < 0:
        parser.error('Request interval must be finite and nonnegative; rate limit retries must be nonnegative.')
    if not math.isfinite(args.max_rate_limit_wait) or args.max_rate_limit_wait < 0:
        parser.error('Maximum rate limit wait must be finite and nonnegative.')
    with asyncio.Runner(loop_factory=selector_loop_factory) as runner:
        runner.run(main(args))
