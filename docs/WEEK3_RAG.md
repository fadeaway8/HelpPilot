# 第 3 周：BM25 + pgvector、RRF、Rerank 与 Ragas

HTTP 服务在 `DB_URI` 有值且 `RAG_BACKEND=auto` 时，用 PostgreSQL 完成知识库检索。
`check_refund_policy` 返回原有的 `doc_id/title/text/score`，另含切片 ID、BM25、RRF 和精排分数。
退款审批与业务数据沿用原有实现。Streamlit、`helppilot.seed` 和旧 `eval.py` 仍使用 Chroma；
可设 `RAG_BACKEND=chroma` 让 HTTP 服务也使用原模式。

## 检索路径

1. 文档和查询使用同一 tokenizer：中文 jieba 搜索分词；英文小写；保留 SKU-9021、USB-C 以及标识符的组成部分。
2. `knowledge_chunks.embedding` 使用与模型一致的 `vector(n)`，HNSW cosine 索引。
3. `content_segmented` 生成 `simple` 配置的 `tsvector`，GIN 对查询词做 OR 召回，避免自然语言问句必须全部匹配。
4. 关键词得分使用实际 BM25：`sum(ln(1+(N-df+0.5)/(df+0.5))*tf*(k1+1)/(tf+k1*(1-b+b*dl/avgdl)))`。
   `knowledge_term_stats` 保存切片级文档频次，`knowledge_index` 保存 N 和总长度。默认 k1=1.2、b=0.75。
   原方案中的 `ts_rank_cd` 是 cover-density 排名；这里用 BM25 满足关键词排序要求。
5. 一条 SQL CTE 对向量 Top-20 和 BM25 Top-20 做 `1/(60+rank)` RRF，保留 Top-20。每路未命中的贡献为 0。
6. CrossEncoder 对候选原文打分，返回 Top-3；默认模型延用项目已有 MiniLM，可配置成中文 BGE。

模型按需加载。Embedding、分词、精排在线程执行；推理有并发限制，取消请求不会提前释放仍在推理的槽位。
服务通过注入工具把同步 LangGraph solver 的工作线程接到 lifespan 管理的异步池，池不会跨事件循环使用。
不在数据库事务中执行模型推理。数据库查询带 statement timeout，检索整体带超时。

## 安装和配置

```powershell
uv sync --extra eval
# 或在已激活的虚拟环境中：
python -m pip install -r requirements.txt -r requirements-eval.txt
```

`.env.example` 列出了所有 `RAG_*` 参数。保持已有英文模型可使用默认 384 维。
面向中文的正式测试建议在首次入库前配置：

```dotenv
RAG_BACKEND=auto
RAG_EMBEDDING_MODEL=BAAI/bge-m3
RAG_EMBEDDING_DIM=1024
RAG_RERANK_MODEL=BAAI/bge-reranker-v2-m3
RAG_RECALL_K=20
RAG_TOP_K=3
```

首次推理会从 Hugging Face 下载模型；BGE 体积和内存占用较大。
维度必须与实际模型输出一致，不再把示例的 1024 写死。已有表维度不同会明确报错，
需要自行备份并迁移知识库表，或用另一数据库重新入库；启动不会删除原表。
相同维度但更换模型也必须重新入库，禁止混用向量空间。

## 入库与启动

```powershell
docker compose up -d --wait
python -m app.rag.ingest
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --loop app.core.persistence:selector_loop_factory
```

`ingest` 默认使用 `helppilot/kb_docs.py`。其中 3 份中文 SKU 规则为明确标记的演示商品，
其余为现有英文政策。替换为真实语料时可传 JSON 文件，顶层是 `id/title/text` 对象数组：

```powershell
python -m app.rag.ingest --documents path/to/kb.json
```

这条命令**替换整个 PostgreSQL 知识库**。分词和 Embedding 成功后才写事务；
切片、词频、索引清单原子提交，重复入库不产生重复记录。切片 ID 由文档 ID 与序号生成，
文档 ID 作为引用保留。应用启动只创建表和索引，不自动下载模型或重建知识库。
空知识库会在首次检索时提示运行入库命令。大规模知识库需改用批量增量入库/后台索引迁移；
当前 BM25 会对所有匹配切片计算分数，小型演示语料上的延迟不能当作生产规模指标。

## 自动化评测

内置 24 条测试题，覆盖 SKU、参数、时限等精确查询，以及中英文口语问题。
每条都有参考答案和文档 ID。评测直接检索并生成只读政策回答，不执行订单、退款、审批工具。

```powershell
# 不调用 Groq/Ragas，验证两组检索与 doc-ID 诊断指标：
python eval_rag.py --retrieval-only

# 先用两题验证 Groq + Ragas 配置（会调用计费 API）：
python eval_rag.py --limit 2 --output output/rag_smoke

# 完整对照：
python eval_rag.py --output output/rag_eval
```

Baseline 是同一 PostgreSQL 知识库的纯向量 Top-3，**不做 Rerank**。
Upgraded 使用双路各 Top-20 → RRF Top-20 → CrossEncoder Top-3。
两组共用 Embedding、生成模型、提示词、参考答案、judge 和 Top-k；先预热两条路径，逐题交替运行顺序。
改变 `RAG_TOP_K` 会同时改变两组 k。检索 P95 包括 Query Embedding、数据库及可选 Rerank，
端到端 P95 另外包括回答生成，均排除预热。P95 用线性插值。

Ragas 固定为 0.3.9，使用该版本的 `evaluate()` API。
同时锁定 `langchain-community==0.3.31`，因为 0.4 删除了 Ragas 该版本导入的旧模块。
`GROQ_API_KEY` 同时供生成和 judge 使用，`RAG_EVAL_GENERATOR_MODEL`、`RAG_EVAL_JUDGE_MODEL` 可分别配置。
Answer Relevancy 使用明确指定的本地 Hugging Face Embedding，无需 OpenAI key。
Groq 每次只支持 `n=1`，因此 Ragas wrapper 启用 `bypass_n=True`，
将 Answer Relevancy 所需的多份生成拆为独立请求。
评测适配器还会在合并 Token 统计前清理未知的 `null` 字段。
这解决了 `langchain-groq 1.1.3` 将某条响应的 `completion_tokens_details=null`
与另一条响应的统计字典合并时产生的 `NoneType is not iterable` 错误。
真实统计值、回答和多次生成均保留，原始响应不会被修改。
通过 `--judge-workers` 和 `--judge-timeout` 控制 judge 并发、单项评测超时，默认 1 与 300 秒。
生成与 judge 共用请求间隔，`--request-interval` 默认为 15 秒，包括 Answer Relevancy 内部多次生成。
Groq 429 时优先按 `Retry-After` 或错误正文的等待时间冷却，再重试当前请求，最多重试 6 次
（`--rate-limit-retries`）。等待期间会打印提示；超出重试次数或冷却超过等待上限则报错，
等待上限 `--max-rate-limit-wait` 默认 120 秒，可显式增大。
不把失败评分当成成功。单题四项指标也会调用多次 LLM，因此可能需要几分钟。
此限速只覆盖当前评测进程；同一 Groq 组织的其他程序也会占用配额。
端到端耗时包含限速等待和重试，检索耗时不包含这些等待。

例如遇到 `RateLimitError: 429`、`tokens per minute (TPM)` 时，等额度恢复后运行：

```powershell
uv run --extra eval python eval_rag.py --limit 1 --judge-workers 1 --request-interval 15 --output output/rag_try_02
```

该命令保持原来的生成模型、judge、四项指标和每题的生成数量，避免改变对照口径。
每分钟额度仍不足时可以增大请求间隔；每日额度耗尽时需等恢复或调整账号配额。

遇到 `APIConnectionError` / `APITimeoutError` 或临时 HTTP 408、409、5xx 时，
适配器会在共享请求间隔约束下按 2、4、8 秒退避，最多重试 3 次。
重试次数与 429 冷却次数独立；单次 HTTP 超时不超过 60 秒，整项指标仍受 `--judge-timeout` 限制。
HTTP 400、401、403 等确定性错误直接报错，取消请求不会重试。
网络持续不可用时仍会停止并保留已完成评分，先检查连接，再用 `--resume` 继续：

```powershell
# 只查询模型列表，不生成回答、不消耗生成 Token：
uv run --extra eval python scripts/check_groq.py --timeout 15

# 连通性恢复后，使用原评测目录续算：
uv run --extra eval python eval_rag.py --resume --output output/rag_full_24_01
```

检查失败时应核对当前终端的网络、DNS、代理及可信证书配置；修改后重新运行诊断。
模型列表 HTTP 200 证明该次元数据请求可达，不保证后续长时间生成请求不会再发生波动。

输出包括：

- `pipeline_records.json`：检索、回答原始记录，在 judge 前保存，便于排查评测失败。
- `run_metadata.json`：生成时的配置、语料清单与预期题目 ID，判断生成阶段是否完整。
- `ragas_progress.json`：按模式、题目、指标保存的 Ragas 进度；每项成功后原子写入。
- `results.json`：配置、语料清单、数据集 SHA256、逐题上下文/回答/分数和汇总。
- `report.md`：两组 Context Recall、Context Precision、Faithfulness、Answer Relevancy、耗时对照表。

`--retrieval-only` 的文档召回率和按文档 ID 判断的切片精确度仅作诊断，不能替代 Ragas 的语义指标；
未运行的 Ragas 指标写 `null/not run`。模型调用异常或 NaN 评分会导致失败，不会写入成功报告。
脚本检查引用文档是否存在以及评测期间语料是否改变。新评测请指定新的 `--output`；
断点续评则使用原目录加 `--resume`，不会覆盖已有成功报告。
自定义题集用 `--dataset questions.json`，格式为 `id/question/ground_truth/reference_doc_ids` 对象数组。
实际运行后可将报告表复制进 README；此仓库不预填虚构的提升百分比。

### 每日配额耗尽与断点续评

`tokens per day (TPD)` 与 `tokens per minute (TPM)` 是不同限制。
请求间隔能降低短时突发，但无法减少一整轮评测的总 Token 消耗。
出现 TPD 限流时，按 Groq 响应给出的等待时间再试，并查看账号 Limits；
该等待时间不保证恢复足以完成剩余所有评测的额度。

如果响应建议等六到九分钟，超过默认 120 秒上限，评测会保存进度后退出。
希望自动等待时，可将单次冷却上限设为 900 秒，同时将整项指标超时增大到 3600 秒：

```powershell
uv run --extra eval python eval_rag.py --resume --output output/rag_full_24_01 --max-rate-limit-wait 900 --judge-timeout 3600
```

这允许每次限流等待最多 15 分钟，单项指标最多运行一小时；HTTP 请求本身仍最多等待 60 秒。
重试次数和总超时限制依然生效，不能保证一次完成全部剩余题目，也不会提高账号每日额度。
出现 `Groq 429: waiting at least ...s` 时按提示等待，分钟级无新评分可能是在冷却中。
退出时打印的续评命令会保留本次等待与超时参数。

已经保存完整两组回答时，可复用原目录中的 `pipeline_records.json`：

```powershell
uv run --extra eval python eval_rag.py --resume --output output/rag_full_24_01 --judge-workers 1 --request-interval 15
```

`--resume` 跳过检索、回答生成及数据库连接，只计算尚未持久化的 Ragas 评分。
每次只提交一题的一项指标并落盘，再进入下一项，减少异常退出时未开始的任务。
再次中断后仍使用同一命令和目录。两组 × 24 题 × 4 项指标全部完成后才输出最终报告。
已完成的目录会直接显示报告，不再调用 API。

续评会校验原始问题/回答/上下文的哈希，以及 judge 和评分 Embedding 模型，禁止混合不同实验。
修改模型需要开始新实验；续评时不要额外传 `--limit`、`--dataset` 或 `--retrieval-only`。
如果生成阶段本身尚未完整完成、原始回答为空，续评会明确拒绝，避免把半轮实验作为完整报告。

兼容旧版只保存了 `pipeline_records.json` 的目录：已保存回答可以复用；
旧版没有落盘的 judge 分数无法恢复，需要重新评分。原始生成模型和语料清单缺失时，
报告会标注来源信息未记录，不用当前 `.env` 猜测补填。
这也是 `output/rag_full_24_01` 首次续评时的行为，后续新评分将逐项保存。

## 验证

```powershell
python -m unittest discover -s tests -v
# 可选真实数据库测试（会创建并清理随机 schema）：
$env:TEST_POSTGRES_URI='postgresql://admin:password123@127.0.0.1:5432/helppilot?sslmode=disable'
python -m unittest discover -s tests -p test_rag_postgres.py -v
```

数据库测试使用确定性的 3 维模型替身，不下载模型，实际执行 pgvector、GIN、BM25 和 RRF SQL，
核对手算 BM25/RRF，验证精确 SKU 召回、重建幂等、模型/维度校验及两类索引的可用性。
默认单元测试还覆盖取消请求后的推理并发限制、非有限分数、线程桥接和报告诚实性。

### 本次改造的验证记录

本机默认回归套件：90 项中 51 项通过、39 项因未配置 PostgreSQL/Redis 测试地址而跳过。
另外在临时 PGlite PostgreSQL + pgvector 实例中单独运行 6 项 RAG SQL 集成测试并通过；
该实例用于验证 SQL 行为，不能替代目标 PostgreSQL 16 的多进程部署验收。
使用本机缓存的真实 MiniLM Embedding 和 CrossEncoder，成功入库 14 个切片并完成两组检索。
`eval_rag.py --retrieval-only --limit 2` 已实际运行，输出位于 `output/rag_retrieval_smoke/`。
这仅是两题、英文模型和临时数据库的检索功能检查。
经用户授权，仅发送内置演示数据到 Groq 后，又完成了 1 题、两种模式的真实 Ragas 冒烟测试，
四项质量评分、原始回答和耗时保存在 `output/rag_ragas_smoke/`。
这两份冒烟报告仅验证单题/两题链路，不能替代完整评测或生产性能结论。

完整 24 题对照评分已于 2026-12-09 完成，结果在 `output/rag_full_24_01/`。
2026-12-10 核对确认：两组各 24 条回答、各 96 项有效评分，合计 192 项；
题目及参考答案与内置测试集一致，结果与断点逐项相符，原始回答/上下文及哈希一致，
汇总均值和 P95 均可从逐题记录重算得到。README 的 Week 3 表已回填本轮实测值。

本轮总体 Context Precision 从 0.8889 提升至 0.9444，Faithfulness 从 0.8438 提升至 0.8750，
Answer Relevancy 从 0.6612 提升至 0.6915，Context Recall 均为 1.0000。
检索 P95 从 39.6262 ms 升至 399.0608 ms；按文档 ID 判断的切片精确度从 0.3611 降至 0.3472。
口语问题子集的 Context Precision 从 0.9242 降至 0.8788；整体提升并不覆盖所有子集。

本轮验收结论：功能闭环与 24 题演示集评测完成。原始生成/检索配置和语料清单在旧版回答文件中缺失，
因此严格可复现对照仍待补齐。端到端耗时含限速及重试，演示集上的 P95 也不等同生产负载性能。

实现参考：[PostgreSQL 全文检索排名](https://www.postgresql.org/docs/16/textsearch-controls.html)、
[pgvector HNSW](https://github.com/pgvector/pgvector#hnsw)、
[Ragas 0.3.9 evaluate](https://docs.ragas.io/en/v0.3.9/references/evaluate/)。
