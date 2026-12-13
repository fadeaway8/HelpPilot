# HelpPilot RAG evaluation

Run: 2026-12-07T02:34:04.688465+00:00; samples per mode: 1.
Metrics measured by Ragas 0.3.9.

| Metric | Baseline (vector) | Hybrid + rerank |
|---|---:|---:|
| context_recall | 1.0000 | 1.0000 |
| context_precision | 1.0000 | 1.0000 |
| faithfulness | 0.6667 | 0.6667 |
| answer_relevancy | 0.5070 | 0.6909 |
| Document recall@k (diagnostic) | 1.0000 | 1.0000 |
| Passage precision@k by doc ID (diagnostic) | 0.3333 | 0.3333 |
| Retrieval P95 (ms, embedding + DB + optional rerank) | 27.4916 | 414.4887 |
| End-to-end P95 (ms, includes generation when enabled) | 1636.2413 | 14164.8890 |

Warm-up runs are excluded. Both modes use the same corpus, embedder, generator, judge and k.
End-to-end timings include configured API pacing and retries; retrieval timings do not.
Small demo-corpus timings are not production capacity claims. Raw contexts, answers and per-case scores are in results.json.
