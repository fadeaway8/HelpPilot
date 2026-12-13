# HelpPilot RAG evaluation

Run: 2026-12-12T11:35:46.518841+00:00; samples per mode: 24.
Retrieval-only diagnostics; Ragas was NOT run.

| Metric | Baseline (vector) | Hybrid + rerank |
|---|---:|---:|
| context_recall | not run | not run |
| context_precision | not run | not run |
| faithfulness | not run | not run |
| answer_relevancy | not run | not run |
| Document recall@k (diagnostic) | 0.9167 | 1.0000 |
| Passage precision@k by doc ID (diagnostic) | 0.3750 | 0.3750 |
| Retrieval P95 (ms, embedding + DB + optional rerank) | 38.5776 | 414.9148 |
| End-to-end P95 (ms, includes generation when enabled) | 38.5838 | 414.9192 |

Warm-up runs are excluded. Both modes use the same corpus, embedder, generator, judge and k.
End-to-end timings include configured API pacing and retries; retrieval timings do not.
Small demo-corpus timings are not production capacity claims. Raw contexts, answers and per-case scores are in results.json.
