# HelpPilot RAG evaluation

Run: 2026-12-12T11:34:33.292012+00:00; samples per mode: 24.
Retrieval-only diagnostics; Ragas was NOT run.

| Metric | Baseline (vector) | Hybrid + rerank |
|---|---:|---:|
| context_recall | not run | not run |
| context_precision | not run | not run |
| faithfulness | not run | not run |
| answer_relevancy | not run | not run |
| Document recall@k (diagnostic) | 0.9167 | 0.8750 |
| Passage precision@k by doc ID (diagnostic) | 0.3750 | 0.3333 |
| Retrieval P95 (ms, embedding + DB + optional rerank) | 43.8847 | 828.7009 |
| End-to-end P95 (ms, includes generation when enabled) | 43.8890 | 828.7041 |

Warm-up runs are excluded. Both modes use the same corpus, embedder, generator, judge and k.
End-to-end timings include configured API pacing and retries; retrieval timings do not.
Small demo-corpus timings are not production capacity claims. Raw contexts, answers and per-case scores are in results.json.
