# HelpPilot benchmark (mock)

Configured users: 100; source: `mock_chat_final_stats.csv`.

QPS includes only POST requests; TTFT is a separate metric. Full stream duration includes consumption.

| Metric | Requests | Failures | RPS | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|
| /api/v1/chat/stream [SSE total] | 820 | 0 | 12.17 | 6800 | 9900 |
| TTFT (First Token Latency) | 820 | 0 | 12.17 | 6400 | 9500 |

Endpoint QPS: 12.17.

Refund safety requires the fixture verifier and SQL ledger; HTTP 409 alone is insufficient.
Five hot tickets test contention after five decisions; their RPS is not sustained new-refund throughput.
Record server settings, hardware, duration and dependency versions alongside this report.
