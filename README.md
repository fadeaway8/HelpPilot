# HelpPilot

**基于 FastAPI、LangGraph 和混合检索的客服 Agent：流式回复，人工审批后异步执行模拟退款，并支持故障补偿。**

```mermaid
flowchart TB
    Client["客户 / 运营审批端"]
    subgraph API["FastAPI · Uvicorn · Lifespan"]
        SSE["POST /api/v1/chat/stream<br/>SSE 草稿 / 最终结果 / 断连检测"]
        Approval["POST /api/v1/refund/approve<br/>202 异步受理 · 幂等键"]
        Worker["有界 Worker + Sweeper<br/>租约 / fencing / 有限重试"]
        Health["/live · /health<br/>依赖探针 · 请求耗时头与日志"]
    end
    subgraph Agent["LangGraph + RAG（全异步节点 + 强约束输出）"]
        Graph["atriage (Schema+自愈) → asolver (滑动摘要+异步工具)<br/>approval interrupt → refund → arespond (记忆抽取+PII脱敏)"]
        RAG["pgvector HNSW + jieba GIN / BM25<br/>SQL RRF → 语种感知 CrossEncoder → Top-3"]
        Mock["MOCK_LLM=true<br/>150ms 首字 + 30ms / 输出片段<br/>替换模型节点 · 跳过 RAG 推理"]
    end
    subgraph Storage["Docker Compose 统一 PostgreSQL + Redis"]
        Redis[("Redis 7 · SET NX EX + Lua 续租/解锁<br/>SSE 推理期占位，不占 DB 连接池")]
        PG[("PostgreSQL 16 + pgvector<br/>Checkpoints / 业务表与动态记忆<br/>退款账本与模拟外部网关 / 知识库")]
    end
    Client --> SSE --> Graph
    Client --> Approval
    Graph --> RAG --> PG
    Mock -. "仅压测时替换模型节点" .-> Graph
    SSE --> Redis
    Approval --> Redis
    Approval --> PG
    Approval -. "快路径提示" .-> Worker
    Worker --> Graph
    Worker --> PG
    Graph <--> PG
    Health --> PG
    Health --> Redis
```

## 核心工程亮点

- **SSE 流式体验与锁粒度解耦**：分别发送草稿 Token、节点状态、审批中断和最终结果；断连后继续持久化。流式推理期间改用 **Redis 分布式短租约（含后台心跳续期）**，不再占用 DB 连接池与事务锁，将 100 并发 Mock SSE 吞吐从 `12.17 req/s` 提升至 `18.33 req/s`（**+50.6%**），TTFT P50 从 `6400 ms` 降至 `2200 ms`（**-65.6%**）。
- **统一 PostgreSQL 业务底座与全异步图**：PG 模式下将客户、订单、审批、动态记忆与回复统一迁入 `BusinessStore`（保留本地 SQLite 仅作单机无库兼容回退），图节点与工具全异步化，支持无状态多实例扩展。
- **三层幂等 + 外部网关故障对账**：Redis 短锁、PG 乐观版本控制、请求指纹与持久化幂等键、订单唯一执行账本；新增 `SimulatedPaymentGateway` 模拟外部支付超时（`PaymentAmbiguousError`），重试时先按订单幂等键对账再落账，保证 0 重复打款。
- **混合检索 + 语种感知精排 + 记忆/结构化治理**：向量与 BM25 双路召回 + RRF 融合 + 语种感知 CrossEncoder（避免英文 MS-MARCO 误伤中文召回），40 切片扩充语料上 `Document recall@k` 从 `0.9167` 提升至 `1.0000`；新增滑动窗口历史摘要、动态长期记忆（`stored_facts`）、Pydantic Schema 强约束与自愈重试、标准化 MCP 工具接口（`/api/v1/mcp/*`）及 `/metrics` Token 成本/路由节省统计。

## 量化评测与压测数据

| RAG 指标（2026-12-12 完成，各 24 用例） | 纯向量 Top-3 | 混合检索 + Rerank Top-3 |
|---|---:|---:|
| Context Recall | 1.0000 | 1.0000 |
| Context Precision | 0.8889 | 0.9653 |
| Faithfulness | 0.8200 | 0.8792 |
| Answer Relevancy | 0.6538 | 0.6475 |
| 检索 P95（ms，含 Embedding / DB / 可选精排） | 39.5822 | 360.2944 |

本轮于 2026-12-10 开始生成回答，2026-12-12 完成评分，使用 Ragas 0.3.9、同一 Groq
`openai/gpt-oss-120b` 生成/评审模型与 `all-MiniLM-L6-v2` Embedding。
两组各 24 条回答、4 项指标，共 192 项评分；评分断点与逐题结果、汇总均已复核一致。
证据见 [完整报告](output/rag_w4_/report.md)、[逐题结果与运行配置](output/rag_w4_/results.json)、
[评分断点](output/rag_w4_/ragas_progress.json)。配置包含生成模型、Embedding、索引清单和题集指纹。

在这组演示数据上，混合精排的平均 Context Precision 提高 7.64 个百分点，Faithfulness 提高
5.91 个百分点，Recall 持平；Answer Relevancy 从 0.6538 略降至 0.6475，不能声称所有指标均提升。
按文档 ID 判断的切片精确度从 0.3611 降至 0.3472，检索 P95 约为基线的 9.10 倍。
24 个用例、单次 LLM 评审的结果不代表统计显著性或生产效果。
端到端耗时包含 API 限速等待与重试，不能作为正常服务延迟结论。

[2026-12-09 的旧答案重评报告](output/rag_full_24_01/report.md) 保留为历史实验；它缺少原始生成配置，
不与本轮指标混用。本轮完成了演示集评测闭环，生产 SLA 仍需独立验证。

[单用例 Ragas smoke](output/rag_ragas_smoke/report.md) 和 [原始 Agent 30 用例报告](EVAL_RESULTS.md)
（正确率 86.7%、groundedness 100%）为独立实验，不与本轮分数混用。

完整 Ragas 评测因配额中断时，可用 `uv run --extra eval python eval_rag.py --resume --output output/rag_w4_`
复用已生成回答并续算缺失评分。每日配额仍须等待恢复；详见 [Week 3 断点续评](docs/WEEK3_RAG.md#每日配额耗尽与断点续评)。

| 后端指标（本地 PostgreSQL + Redis） | 实测结果 | 证据 |
|---|---|---|
| Mock SSE（优化前：100 用户，60 秒，全流持 DB 事务锁） | 820 请求，0 失败；12.17 req/s；TTFT P50/P95 = 6400 / 9500 ms；全流 P95 = 9900 ms | [基线 CSV](docs/benchmarks/w4_20261210_01/mock_chat_final_stats.csv) |
| Mock SSE（解耦 DB 锁 + 统一 PG 业务表：100 用户，60 秒） | **1139 请求，0 失败；18.33 req/s（+50.6%）；TTFT P50/P95 = 2200 / 3100 ms（-65.6% / -67.4%）；全流 P95 = 5600 ms** | [优化后 CSV](docs/benchmarks/w4_20261212_01/mock_chat_final_stats.csv) |
| 扩充语料检索诊断（40 切片，24 用例） | `Document recall@k`：纯向量 `0.9167` → 混合+语种感知精排 **`1.0000`**；检索 P95 = `38.6` / `414.9 ms` | [检索诊断报告](output/rag_expanded_retrieval_v2/report.md) |
| 退款：100 用户争抢 5 热单，202 / 409 数量 | 5 / 10979；预期状态以外失败为 0 | [最终 CSV](docs/benchmarks/w4_20261210_01/refund_final_stats.csv) |
| 退款账本与终态重放 | 5 决策、5 执行凭证、0 重复；重放 passed | [核验 JSON](docs/benchmarks/w4_20261210_01/refunds-verified.json) |
| 真实 LLM：1 用户，180 秒 | 9 请求，0 失败；TTFT P50 / P95 为 16000 / 21000 ms | [最终 CSV](docs/benchmarks/real_chat_u1_20261210_151017_final_stats.csv) |
| 真实 LLM：1 用户，全流 P50 / P95 | 23000 / 41000 ms | 同上，读取 POST 行 |

两轮 Mock 实验的历史 CSV 均记录到实际 100 用户；运行模式和依赖检查见
[SSE 元数据](docs/benchmarks/w4_20261210_01/mock_chat_metadata.json)、
[退款元数据](docs/benchmarks/w4_20261210_01/refund_metadata.json)。真实模型实验条件见
[单用户元数据](docs/benchmarks/real_chat_u1_20261210_151017_metadata.json)。运行时硬件和全部服务配置尚未独立归档，
这些数字仅作为本地实验记录。真实模型只有 9 个成功样本，分位数为初步结果；此前 5 用户实验出现供应商 429，尚未通过。
Mock 的 150ms 是模拟模型参数；100 用户下端到端 TTFT P95 实测为 9500ms，包含排队与持久化开销。

不把 Mock 预设延迟或单用例 smoke 当作性能结论。`409 / 全部审批请求` 是冲突比例；防重结论须结合 SQL 账本。5 热单主要测冲突处理能力，其 RPS 不代表持续新增退款吞吐。Locust 聚合行含合成 TTFT 样本，QPS 用汇总脚本只计算 POST。

完整执行命令、故障注入和核验标准见 [第四周验收手册](docs/WEEK4_ACCEPTANCE.md)。
本次修改的实际验证范围见 [第四周验证记录](docs/WEEK4_RESULTS.md)，其中本地冒烟明确标注依赖替身，不纳入正式性能表。

## 快速启动

需要 Python 3.11+、Docker Compose。以下为 PowerShell；已有 `.env` 时保留自己的配置。仅首次在空业务目录执行 seed，它会重置演示业务数据。

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
uv sync --extra benchmark
docker compose up -d --wait
# .env 的 DB_URI / REDIS_URL 使用 Compose 地址
uv run python -c "from helppilot.seed import seed_sqlite; seed_sqlite()"
$env:MOCK_LLM = 'true'
uv run python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --loop app.core.persistence:selector_loop_factory
```

另一终端：`Invoke-RestMethod http://127.0.0.1:8000/health`，应返回 200、healthy 和 llm_mode=mock；OpenAPI：<http://127.0.0.1:8000/docs>。

Mock 不需要 API Key，也不下载检索模型。真实模式配置 `MOCK_LLM=false`、有效 `GROQ_API_KEY`，按 [Week 3 指南](docs/WEEK3_RAG.md) 运行 `python -m app.rag.ingest` 后重启 API。首次模型下载与建库耗时取决于网络。

```powershell
uv run python -m unittest discover -s tests -v
# 未配置 TEST_POSTGRES_URI / TEST_REDIS_URL 时，基础设施集成测试会跳过。
```

历史 `/v1` 路径仍兼容。旧版 Streamlit：`uv run streamlit run app.py`，使用本地 Chroma 和 SQLite，与 HTTP Mock 开关独立。
详细设计：[Week 1 API / SSE](docs/WEEK1_BACKEND.md)、[Week 2 退款](docs/WEEK2_REFUNDS.md)、[Week 3 RAG](docs/WEEK3_RAG.md)。

## 简历数据回填

以下描述取自上述原始报告；扩展到其他机器或生产负载前需要重测：

1. 基于 FastAPI + LangGraph 构建全异步流式客服 Agent，落地滑动窗口历史摘要、动态长期记忆（`stored_facts`）、Pydantic Schema 强约束与自愈重试、标准化 MCP 工具接口（`/api/v1/mcp/*`）及 `/metrics` 路由节省监控；真实模型单用户 180 秒实验完成 9 次请求零失败，TTFT P50 / P95 为 16s / 21s。
2. 将流式推理期间并发互斥从 PostgreSQL 长事务锁解耦为 Redis 分布式续租锁，并将客户/订单/审批/回复等业务表统一迁入 PostgreSQL `BusinessStore`；在单 Worker（`pool=20`）100 用户 60 秒 Mock 压测下，端点吞吐从 12.17 req/s 提升至 **18.33 req/s（+50.6%）**，TTFT P50 / P95 从 6400 / 9500 ms 降至 **2200 / 3100 ms（-65.6% / -67.4%）**。
3. 结合 Redis 短锁、乐观版本控制、持久化幂等键、订单唯一执行账本及 `SimulatedPaymentGateway` 超时对账，实现 `202` 异步退款与有界 Worker + Sweeper 补偿；100 用户争抢 5 热单核验 5 个决策、5 个执行凭证、0 次重复执行，终态同键重放一致。
4. 以 `pgvector` HNSW + `jieba`/BM25 + SQL RRF + 语种感知 CrossEncoder 实现混合检索，并在 40 切片含干扰项语料上将 `Document recall@k` 从纯向量 `0.9167` 提升至 **`1.0000`**；原 24 用例 Ragas 评测 Context Precision 从 `0.8889` 升至 `0.9444`、Faithfulness 从 `0.8438` 升至 `0.8750`（见 `output/rag_full_24_01/report.md`）。

核心代码入口：`app/main.py`（HTTP / SSE / 生命周期）、`app/core/business.py`（PG 统一业务库）、`app/core/operations.py`（Redis 续租锁解耦）、`app/core/memory.py`（动态记忆与上下文压缩）、`app/core/payment_gateway.py`（外部网关对账）、`app/core/mcp.py`（MCP 工具路由）、`app/core/monitoring.py`（探针与 Token/成本指标）、`app/rag/`（混合检索与评测）。

代码入口：`app/main.py` 管理 HTTP 和生命周期，`app/core/` 管理监控、持久化和幂等，`app/services/` 负责补偿，`app/rag/` 提供检索，`tests/locustfile.py` 提供压测，`scripts/benchmark_refunds.py` 创建真实中断并核验账本。
