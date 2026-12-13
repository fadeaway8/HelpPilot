# HelpPilot RAG evaluation

Run: 2026-12-12T11:42:21.295902+00:00; samples per mode: 2.
Metrics measured by Ragas 0.3.9.

| Metric | Baseline (vector) | Hybrid + rerank |
|---|---:|---:|
| context_recall | 1.0000 | 1.0000 |
| context_precision | 1.0000 | 1.0000 |
| faithfulness | 0.5833 | 0.8333 |
| answer_relevancy | 0.6653 | 0.5738 |
| Document recall@k (diagnostic) | 1.0000 | 1.0000 |
| Passage precision@k by doc ID (diagnostic) | 0.3333 | 0.3333 |
| Retrieval P95 (ms, embedding + DB + optional rerank) | 30.9221 | 40.9403 |
| End-to-end P95 (ms, includes generation when enabled) | 14520.1688 | 15014.0494 |

Warm-up runs are excluded. Both modes use the same corpus, embedder, generator, judge and k.
End-to-end timings include configured API pacing and retries; retrieval timings do not.
Small demo-corpus timings are not production capacity claims. Raw contexts, answers and per-case scores are in results.json.
