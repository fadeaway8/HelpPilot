# HelpPilot benchmark (mock)

Configured users: 100; source: `mock_chat_final_stats.csv`.

QPS includes only POST requests; TTFT is a separate metric. Full stream duration includes consumption.

| Metric | Requests | Failures | RPS | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|
| /api/v1/chat/stream [SSE total] | 1139 | 0 | 18.33 | 4700 | 5600 |
| TTFT (First Token Latency) | 1139 | 0 | 18.33 | 2200 | 3100 |

Endpoint QPS: 18.33.

Refund safety requires the fixture verifier and SQL ledger; HTTP 409 alone is insufficient.
Five hot tickets test contention after five decisions; their RPS is not sustained new-refund throughput.
Record server settings, hardware, duration and dependency versions alongside this report.
