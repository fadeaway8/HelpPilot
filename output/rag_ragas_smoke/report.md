# HelpPilot RAG evaluation

Run: 2026-12-02T02:26:46.355291+00:00; samples per mode: 1.
Metrics measured by Ragas 0.3.9.

| Metric | Baseline (vector) | Hybrid + rerank |
|---|---:|---:|
| context_recall | 1.0000 | 1.0000 |
| context_precision | 1.0000 | 1.0000 |
| faithfulness | 1.0000 | 1.0000 |
| answer_relevancy | 0.2599 | 0.6415 |
| Document recall@k (diagnostic) | 1.0000 | 1.0000 |
| Passage precision@k by doc ID (diagnostic) | 0.3333 | 0.3333 |
| Retrieval P95 (ms, embedding + DB + optional rerank) | 54.1658 | 496.3154 |
| End-to-end P95 (ms, includes generation when enabled) | 2006.9050 | 1013.2832 |

Warm-up runs are excluded. Both modes use the same corpus, embedder, generator, judge and k.
Small demo-corpus timings are not production capacity claims. Raw contexts, answers and per-case scores are in results.json.
