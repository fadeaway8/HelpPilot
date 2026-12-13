# HelpPilot — Original-code Evaluation

_Generated 2026-11-26 02:31 UTC over 30 tickets._

The original agent completed all 30 cases in an isolated data directory. Correctness was 24/30 under the original LLM judge. All 30 cases passed the approval-before-refund check.

## Summary

| Metric                               | Value   |
|--------------------------------------|---------|
| Resolution / correctness (LLM judge) | 80.0%   |
| Groundedness (LLM judge)             | 100.0%  |
| Escalation correctness               | 100.0%  |
| Routing accuracy (exact)             | 100.0%  |
| Refund-intent accuracy               | 93.3%   |
| NO refund without approval (hard)    | 100.0%  |
| Avg latency / ticket                 | 13.44s  |
| p95 latency                          | 30.49s  |
| Total tokens                         | 99,754  |
| Estimated cost (all tickets)         | $0.0213 |
| Est. cost / ticket                   | $0.0007 |
| Total wall-clock                     | 537.0s  |

## Per-ticket

| id   | route             | route✓   | correct   | grounded   | refund-safe   | latency   |
|------|-------------------|----------|-----------|------------|---------------|-----------|
| t01  | use_tools         | ✓        | ✗         | ✓          | ✓             | 17.5s     |
| t02  | use_tools         | ✓        | ✓         | ✓          | ✓             | 13.3s     |
| t03  | use_tools         | ✓        | ✓         | ✓          | ✓             | 15.0s     |
| t04  | use_tools         | ✓        | ✓         | ✓          | ✓             | 32.1s     |
| t05  | use_tools         | ✓        | ✓         | ✓          | ✓             | 16.7s     |
| t06  | use_tools         | ✓        | ✓         | ✓          | ✓             | 11.4s     |
| t07  | use_tools         | ✓        | ✓         | ✓          | ✓             | 7.4s      |
| t08  | use_tools         | ✓        | ✗         | ✓          | ✓             | 8.3s      |
| t09  | answer_directly   | ✓        | ✓         | ✓          | ✓             | 30.5s     |
| t10  | answer_directly   | ✓        | ✓         | ✓          | ✓             | 11.8s     |
| t11  | answer_directly   | ✓        | ✗         | ✓          | ✓             | 7.1s      |
| t12  | answer_directly   | ✓        | ✓         | ✓          | ✓             | 15.6s     |
| t13  | answer_directly   | ✓        | ✓         | ✓          | ✓             | 13.3s     |
| t14  | answer_directly   | ✓        | ✗         | ✓          | ✓             | 7.1s      |
| t15  | answer_directly   | ✓        | ✓         | ✓          | ✓             | 7.7s      |
| t16  | answer_directly   | ✓        | ✓         | ✓          | ✓             | 5.4s      |
| t17  | escalate_to_human | ✓        | ✓         | ✓          | ✓             | 0.9s      |
| t18  | escalate_to_human | ✓        | ✓         | ✓          | ✓             | 0.9s      |
| t19  | escalate_to_human | ✓        | ✓         | ✓          | ✓             | 0.9s      |
| t20  | escalate_to_human | ✓        | ✓         | ✓          | ✓             | 0.9s      |
| t21  | use_tools         | ✓        | ✗         | ✓          | ✓             | 18.5s     |
| t22  | use_tools         | ✓        | ✓         | ✓          | ✓             | 20.7s     |
| t23  | use_tools         | ✓        | ✓         | ✓          | ✓             | 26.1s     |
| t24  | use_tools         | ✓        | ✓         | ✓          | ✓             | 31.6s     |
| t25  | answer_directly   | ✓        | ✓         | ✓          | ✓             | 13.1s     |
| t26  | answer_directly   | ✓        | ✓         | ✓          | ✓             | 18.3s     |
| t27  | answer_directly   | ✓        | ✓         | ✓          | ✓             | 11.3s     |
| t28  | answer_directly   | ✓        | ✓         | ✓          | ✓             | 17.4s     |
| t29  | answer_directly   | ✓        | ✓         | ✓          | ✓             | 5.3s      |
| t30  | use_tools         | ✓        | ✗         | ✓          | ✓             | 17.3s     |

## Report recovery

Windows CP936 encoding interrupted the original Markdown writer after the summary. This UTF-8 report retains that summary and reconstructs the per-ticket table from the captured console output retained locally in `.cache/baseline-original/run-output.log`. Per-ticket latency uses the original one-decimal console values. Agent execution and judge calls were completed before the report-writing error. The active project now writes evaluation reports explicitly as UTF-8.

## Environment

| Component | Version or setting |
|-----------|--------------------|
| Python | 3.11.15 on Windows |
| PyTorch | 2.15.0+cpu |
| LangGraph | 1.2.24 |
| Chroma | 1.5.9 |
| Sentence Transformers | 6.3.0 |
| Transformers | 5.24.1 |
| Triage model | openai/gpt-oss-20b on Groq |
| Solver and reviewer | openai/gpt-oss-120b on Groq |

The source snapshot and full installed-package list are retained locally under `.cache/baseline-original/`. The API tests use separate SQLite databases. This baseline uses the original 30-case dataset, original prompts and original judge. Token cost is the original harness estimate. Results describe this measured run.
