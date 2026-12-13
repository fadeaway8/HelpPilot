# 第四周验收：监控、Locust 与可追溯数据

以下为 **Windows PowerShell** 命令，从项目根目录执行。Linux/macOS 可使用同一 Python CLI，将环境变量语法换成 `export`。整个验收用独立 PostgreSQL 数据库和 `tmp/` 业务目录，不覆盖已有演示数据。退款是 SQL 事务内的模拟支付。

## 1. 安装与隔离环境

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
uv sync --extra benchmark
# 等价：python -m pip install -r requirements.txt -r requirements-benchmark.txt
docker compose up -d --wait
docker compose ps

# 每次完整实验换一个后缀；下列数据库名按示例固定，已经存在时不要重复 createdb。
docker compose exec -T postgres createdb -U admin helppilot_w4_acceptance
$env:DB_URI = 'postgresql://admin:password123@127.0.0.1:5432/helppilot_w4_acceptance?sslmode=disable'
$env:REDIS_URL = 'redis://127.0.0.1:6379/0'
$env:HELPPILOT_DATA_DIR = Join-Path (Get-Location) 'tmp/w4-acceptance'
$env:MOCK_LLM = 'true'
$env:LANGSMITH_TRACING = 'false'
$env:DB_POOL_MAX_SIZE = '20'
$env:REFUND_WORKER_CONCURRENCY = '4'
New-Item -ItemType Directory -Force docs/benchmarks | Out-Null

# 仅初始化这个新的、空的业务目录。已有数据时不要重复 seed（它会重置演示业务表）。
uv run python -c "from helppilot.seed import seed_sqlite; seed_sqlite()"
uv run python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --loop app.core.persistence:selector_loop_factory --log-level info
```

如果 Compose 用户、密码、端口有自定义，以上连接信息同步修改。最后一行保持在终端 A 前台运行。Windows 的 selector loop 参数不可省略；避免在压测中使用 `--reload`。默认 1 个 Uvicorn worker。

另开终端 B，设置相同的隔离参数（以下脚本也需要它们）：

```powershell
$env:DB_URI = 'postgresql://admin:password123@127.0.0.1:5432/helppilot_w4_acceptance?sslmode=disable'
$env:REDIS_URL = 'redis://127.0.0.1:6379/0'
$env:HELPPILOT_DATA_DIR = Join-Path (Get-Location) 'tmp/w4-acceptance'
$env:MOCK_LLM = 'true'
# 防止旧的测试变量把夹具脚本连到另一台数据库。
Remove-Item Env:TEST_POSTGRES_URI -ErrorAction SilentlyContinue
Invoke-RestMethod http://127.0.0.1:8000/live
$probe = Invoke-WebRequest http://127.0.0.1:8000/health -UseBasicParsing
$probe.Content
$probe.Headers['X-Process-Time-Ms']
```

通过条件：`/live` 返回 alive；`/health` HTTP 200，status=healthy，postgres / redis / business_sqlite / checkpoints 均为 ok，checkpoint_backend=postgres，llm_mode=mock，rag_backend=disabled_mock；耗时头为非负数字。

`MOCK_LLM` 只接受 true/false/1/0，默认 false。Mock 替换 triage、solver、reviewer，不调用 Groq 或检索模型；它保留真实 LangGraph、checkpoint、Redis 锁、SQL 和回复持久化。150ms 与 30ms 是模型模拟参数，端到端 TTFT 还包含排队和数据库耗时，不能把配置值写成实测指标。此模式不证明 RAG 或真实模型效果。

## 2. 回归与流式冒烟

```powershell
uv run python -m unittest discover -s tests -v
@'
import json, uuid, httpx
with httpx.Client(trust_env=False, timeout=120) as client:
    with client.stream('POST', 'http://127.0.0.1:8000/api/v1/chat/stream',
                       json={'thread_id': 'accept-'+uuid.uuid4().hex, 'message': 'hello'}) as r:
        assert r.status_code == 200, r.status_code
        print('response headers ms:', r.headers['X-Process-Time-Ms'])
        frames = []
        for line in r.iter_lines():
            if line.startswith('data: '):
                data = line[6:]
                print(data, flush=True)
                frames.append(data)
        assert frames[-1] == '[DONE]'
        events = [json.loads(item) for item in frames[:-1]]
        assert not any(e['type'] == 'error' for e in events)
        assert len([e for e in events if e['type'] == 'token']) == 12
        assert any(e['type'] == 'result' and e['status'] == 'completed' for e in events)
'@ | uv run python -
```

通过条件：回归无失败（未配置真实基础设施测试变量时会明确 skip），流式脚本断言通过。草稿并非已审核最终答复。客户端中断连接后服务继续完成当前图并持久化，按 thread_id 查询 `/api/v1/threads/{thread_id}` 验证结果。

可选真实集成回归（只用这个独立测试数据库）：

```powershell
$env:TEST_POSTGRES_URI = $env:DB_URI
$env:TEST_REDIS_URL = $env:REDIS_URL
uv run python -m unittest discover -s tests -v
# 测试完成后移除；夹具脚本优先读取 TEST_POSTGRES_URI。
Remove-Item Env:TEST_POSTGRES_URI,Env:TEST_REDIS_URL -ErrorAction SilentlyContinue
```

## 3. Mock SSE：100 用户、60 秒

```powershell
uv run python -m locust -f tests/locustfile.py ChatSSEUser --host=http://127.0.0.1:8000 --llm-mode=mock --headless -u 100 -r 20 -t 1m --stop-timeout 120 --csv=docs/benchmarks/mock_chat --csv-full-history --html=docs/benchmarks/mock_chat.html
if ($LASTEXITCODE -ne 0) { throw 'Mock SSE load failed; inspect failures CSV' }
uv run python scripts/summarize_benchmark.py docs/benchmarks/mock_chat_final_stats.csv --mode mock --users 100 --output docs/benchmarks/mock_chat.md
```

通过条件：POST 行失败数=0、TTFT 样本数=成功 POST 数。服务器 mode 不匹配、200 流中出现 error、缺 token、缺 result/interrupt、缺 `[DONE]` 均判失败。客户端禁用环境代理并以 1 字节读取粒度避免 TTFT 受默认缓冲影响；POST 耗时显式覆盖为全流消费时间。

看 `POST /api/v1/chat/stream [SSE total]` 的 Requests/s 和 P95；看 `SSE_METRIC / TTFT (First Token Latency)` 的 P50 / P95。不要用 Locust Aggregated 的 Requests/s，合成 TTFT 会被再次计数。以 `*_final_stats.csv` 为最终值：脚本在用户停止后额外导出，避免周期 CSV 漏记尾部请求，同时写入 `*_final_failures.csv` 和 `*_metadata.json`。当前脚本面向单进程负载生成。当前没有预设吞吐通过线：先建立真实基线；有业务 SLA 后再设置阈值。`--stop-timeout` 会等待在途流结束，实际观测窗口可稍长于 60 秒。

## 4. 退款热单冲突与账本防重

夹具通过真实 approval 节点创建 interrupt，不需要 LLM，也不绕过审批。先准备 5 个**全新**工单：

```powershell
uv run python scripts/benchmark_refunds.py prepare --database helppilot_w4_acceptance --data-dir tmp/w4-acceptance --manifest docs/benchmarks/refunds.json --count 5
if ($LASTEXITCODE -ne 0) { throw 'Fixture preparation failed' }

uv run python -m locust -f tests/locustfile.py RefundConflictUser --host=http://127.0.0.1:8000 --llm-mode=mock --refund-fixtures docs/benchmarks/refunds.json --headless -u 100 -r 20 -t 1m --stop-timeout 30 --csv=docs/benchmarks/refund --csv-full-history --html=docs/benchmarks/refund.html
if ($LASTEXITCODE -ne 0) { throw 'Refund load failed; inspect failures CSV' }

uv run python scripts/benchmark_refunds.py verify --database helppilot_w4_acceptance --data-dir tmp/w4-acceptance --manifest docs/benchmarks/refunds.json --poll-timeout 180
if ($LASTEXITCODE -ne 0) { throw 'Ledger or replay verification failed' }
uv run python scripts/summarize_benchmark.py docs/benchmarks/refund_final_stats.csv --mode mock --users 100 --output docs/benchmarks/refund.md
```

通过条件须同时满足：

- CSV 中首次受理 202 共 5 次，409 为预期冲突，其他状态或传输错误为失败。
- verifier 输出 tickets=decisions=executions=5、duplicate_executions=0、terminal_status=COMPLETED、same_key_replay=passed，并保存 `refunds-verified.json`。
- verifier 查询真实 SQL，核对每单仅一个决策和执行凭证、金额一致、请求 DONE；用数据库中保存的获胜键重放两次，必须 200 且正文等于保存的终态结果。未完成或 FAILED 必须验收失败。

重新压测必须换一个 manifest 文件名并重新 prepare；不能复用已决定的工单。固定池主要制造冲突，开始受理后大部分请求自然是“已有决策”409，不可将其宣传为持续新增退款吞吐，也不可仅凭 409 断言资金安全。

SQL 手工核验（用 manifest 的具体 thread_id 列表替换）：

```sql
SELECT t.thread_id, t.status, t.version, t.retry_count,
       (SELECT count(*) FROM refund_requests r WHERE r.thread_id=t.thread_id) AS decisions,
       (SELECT count(*) FROM refund_executions e WHERE e.thread_id=t.thread_id) AS executions
FROM refund_tickets t
WHERE t.thread_id IN ('从 refunds.json 复制第一个 thread_id', '其他 thread_id');
-- 每行 COMPLETED，decisions=1，executions=1；不单凭版本号推断执行次数。
```

## 5. 探针故障注入

仅在上述本地验收环境中操作；每个步骤后恢复容器。PowerShell 遇 503 会抛异常，可用下面的 Python 断言明确验收：

```powershell
docker compose stop redis
uv run python -c "import httpx; c=httpx.Client(trust_env=False,timeout=10); r=c.get('http://127.0.0.1:8000/health'); print(r.status_code,r.text); assert r.status_code==503 and r.json()['dependencies']['redis']=='down'; assert c.get('http://127.0.0.1:8000/live').status_code==200"
docker compose start redis
# 等 redis 恢复后 /health 应为 200，再测试 PostgreSQL。
docker compose stop postgres
uv run python -c "import httpx; c=httpx.Client(trust_env=False,timeout=10); r=c.get('http://127.0.0.1:8000/health'); print(r.status_code,r.text); assert r.status_code==503 and r.json()['dependencies']['postgres']=='down'; assert c.get('http://127.0.0.1:8000/live').status_code==200"
docker compose start postgres
Invoke-RestMethod http://127.0.0.1:8000/health
```

允许 PostgreSQL 重连与容器健康检查所需的恢复时间，再重查直到 healthy。探针并行检查，每项默认限时 2 秒（`HEALTH_CHECK_TIMEOUT`），失败不返回异常文本或连接串。SQLite 模式会显式标记 postgres=skipped；Redis 仍被要求健康。`/live` 不访问依赖。当前探针不检查 Groq 限额、RAG 索引内容或模型服务；这些需要真实模式实验覆盖。

`X-Process-Time-Ms` 在 ASGI response.start 写入，对 SSE 是建流前耗时，不是 TTFT 或全流耗时。`uvicorn.error.helppilot.requests` INFO 日志的 duration_ms 覆盖流消费，默认继承 Uvicorn 日志配置。未消费完的客户端流不要按正常完成请求解释。

## 6. 真实 LLM：小并发 TTFT 与 RAG 评测

先停止终端 A 的 Mock API，在终端 A 配置有效 Groq Key（用 `.env`，不要复制到报告），并执行：

```powershell
$env:MOCK_LLM = 'false'
uv run python -m app.rag.ingest
uv run python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --loop app.core.persistence:selector_loop_factory
```

终端 B：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health  # llm_mode=real、rag_backend=postgres
uv run python -m locust -f tests/locustfile.py ChatSSEUser --host=http://127.0.0.1:8000 --llm-mode=real --headless -u 5 -r 1 -t 1m --stop-timeout 120 --csv=docs/benchmarks/real_chat --html=docs/benchmarks/real_chat.html
if ($LASTEXITCODE -ne 0) { throw 'Real LLM load failed; inspect provider limits and failures CSV' }
uv run python scripts/summarize_benchmark.py docs/benchmarks/real_chat_final_stats.csv --mode real --users 5 --output docs/benchmarks/real_chat.md

# 完整 Ragas 实验独立进行（会调用付费/限额模型）。
uv sync --extra benchmark --extra eval
uv run python eval_rag.py --output output/rag_eval
```

5 用户也可能超出供应商 RPM / TPM；遇 429 应保留失败并降低用户数或延长等待，不把 429 当作通过，不把失败流的 TTFT 混入成功分位数。真实 TTFT 包含 triage、工具、检索、排队及 solver 首个非空 Token。Ragas 表从完整实验的 report.md 回填，不使用 retrieval-only 的诊断值冒充 Ragas。

## 7. 留证与发布检查

保留 CSV、HTML、fixture manifest、核验 JSON 和汇总 Markdown。记录 CPU/RAM/OS、Python/Locust/依赖版本、数据库与 Redis 版本、workers=1、pool=20、worker_concurrency=4、Mock 延迟、持续时长、用户/爬升/等待参数、冷/热启动状态、成功与失败数。分享截图时保留实验条件。

README 的表格和简历占位只回填这些报告支持的结果。`tmp/`、模型缓存、密钥和运行时业务数据库已在 `.gitignore`；本次未删除用户已有临时数据。先审查 Git 差异再提交；当前下载目录没有 `.git` 元数据，因此这里不自动创建 v1.0.0 tag 或推送。仓库恢复后，确认完整验收通过、报告已提交，再由你决定发布版本。

统计接口和 `stream=True` 行为参考 [Locust 官方 API 文档](https://docs.locust.io/en/stable/api.html)。本项目将完整流时长写回 request_meta，额外首字样本使用 request 事件记录；报表据此排除合成事件的重复计数。
