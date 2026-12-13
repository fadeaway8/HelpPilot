# HelpPilot RAG evaluation

Run: 2026-12-10T07:21:56.645712+00:00; samples per mode: 24.
Metrics measured by Ragas 0.3.9.

| Metric | Baseline (vector) | Hybrid + rerank |
|---|---:|---:|
| context_recall | 1.0000 | 1.0000 |
| context_precision | 0.8889 | 0.9653 |
| faithfulness | 0.8200 | 0.8792 |
| answer_relevancy | 0.6538 | 0.6475 |
| Document recall@k (diagnostic) | 1.0000 | 1.0000 |
| Passage precision@k by doc ID (diagnostic) | 0.3611 | 0.3472 |
| Retrieval P95 (ms, embedding + DB + optional rerank) | 39.5822 | 360.2944 |
| End-to-end P95 (ms, includes generation when enabled) | 15313.0452 | 15344.1237 |

Warm-up runs are excluded. Both modes use the same corpus, embedder, generator, judge and k.
End-to-end timings include configured API pacing and retries; retrieval timings do not.
Small demo-corpus timings are not production capacity claims. Raw contexts, answers and per-case scores are in results.json.
