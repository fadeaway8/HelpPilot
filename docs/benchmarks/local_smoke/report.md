# HelpPilot benchmark (mock)

Configured users: 5; source: `chat_final_stats.csv`.

QPS includes only POST requests; TTFT is a separate metric. Full stream duration includes consumption.

| Metric | Requests | Failures | RPS | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|
| /api/v1/chat/stream [SSE total] | 43 | 0 | 4.54 | 560 | 790 |
| TTFT (First Token Latency) | 43 | 0 | 4.54 | 200 | 320 |

Endpoint QPS: 4.54.

Refund safety requires the fixture verifier and SQL ledger; HTTP 409 alone is insufficient.
Five hot tickets test contention after five decisions; their RPS is not sustained new-refund throughput.
Record server settings, hardware, duration and dependency versions alongside this report.
