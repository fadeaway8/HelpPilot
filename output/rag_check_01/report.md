# HelpPilot RAG evaluation

Run: 2026-12-07T02:09:20.810670+00:00; samples per mode: 2.
Retrieval-only diagnostics; Ragas was NOT run.

| Metric | Baseline (vector) | Hybrid + rerank |
|---|---:|---:|
| context_recall | not run | not run |
| context_precision | not run | not run |
| faithfulness | not run | not run |
| answer_relevancy | not run | not run |
| Document recall@k (diagnostic) | 1.0000 | 1.0000 |
| Passage precision@k by doc ID (diagnostic) | 0.3333 | 0.3333 |
| Retrieval P95 (ms, embedding + DB + optional rerank) | 36.6651 | 430.8849 |
| End-to-end P95 (ms, includes generation when enabled) | 36.6680 | 430.8875 |

Warm-up runs are excluded. Both modes use the same corpus, embedder, generator, judge and k.
Small demo-corpus timings are not production capacity claims. Raw contexts, answers and per-case scores are in results.json.
