# HelpPilot RAG evaluation

Run: 2026-12-07T06:54:58.480885+00:00; samples per mode: 24.
Metrics measured by Ragas 0.3.9.

| Metric | Baseline (vector) | Hybrid + rerank |
|---|---:|---:|
| context_recall | 1.0000 | 1.0000 |
| context_precision | 0.8889 | 0.9444 |
| faithfulness | 0.8438 | 0.8750 |
| answer_relevancy | 0.6612 | 0.6915 |
| Document recall@k (diagnostic) | 1.0000 | 1.0000 |
| Passage precision@k by doc ID (diagnostic) | 0.3611 | 0.3472 |
| Retrieval P95 (ms, embedding + DB + optional rerank) | 39.6262 | 399.0608 |
| End-to-end P95 (ms, includes generation when enabled) | 15376.6440 | 15237.1952 |

Both modes reuse saved questions, references, answers and contexts with the same current judge.
End-to-end timings include configured API pacing and retries; retrieval timings do not.
Small demo-corpus timings are not production capacity claims. Raw contexts, answers and per-case scores are in results.json.

Imported saved answers from an older run. Original generator/model/index metadata was not recorded; the current run does not claim to verify that generation provenance.
