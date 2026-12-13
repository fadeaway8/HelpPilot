# 第四周本次修改与验证

首次实现验证日期：2026-12-02（Asia/Shanghai）；用户实验结果复核：2026-12-12。

- 新增环境开关 MOCK_LLM、可调模拟延迟和配置校验；仅替换图内模型节点，保留真实检查点与退款链路。
- `/live` 提供存活探针；`/health` 并行检查 PostgreSQL、Redis、业务 SQLite 和检查点，故障返回脱敏的 503，带依赖状态及 Mock/real 标记。
- ASGI 中间件写入 `X-Process-Time-Ms`，完整请求耗时进入 Uvicorn INFO 日志，SSE 无整流缓冲。
- Locust 按 ChatSSEUser / RefundConflictUser 分场景运行；记录真实 token TTFT 和全流时长，拒绝错误/截断流，区分 202 与预期 409，停机后保存最终 CSV 与元数据。
- 退款夹具通过真实 LangGraph approval interrupt 创建；verifier 校验 SQL 决策/执行账本、金额、完成状态和两次同键终态重放。
- README 改为五个核心板块，架构图明确 SQLite 的实际职责；真实未测指标保留待测。增加 benchmark 可选依赖与锁文件；忽略 tmp/，保留既有数据。

## 已执行

| 验证 | 结果 |
|---|---|
| `python -m unittest discover -s tests -v` | 98 项：59 通过，39 因未配置真实基础设施而跳过；0 失败 |
| 新增健康/Mock 配置与真实图流式测试 | 6 项通过：无 Key 流式、检查点持久化、健康、Redis/PG 故障、超时、配置校验 |
| 新增报表测试 | 2 项通过：排除 TTFT 双重计数，拒绝空实验 |
| 真实 socket + Locust 本地冒烟 | 正常流退出 0；流内 429 注入退出 1；最终 POST 与 TTFT 样本数一致 |
| Python compileall | 通过 |
| `uv lock --check --offline` | 通过，Locust 2.47.0 已锁定 |

本地冒烟的依赖替身和原始 CSV 说明在 [local_smoke](benchmarks/local_smoke/README.md)。它不是正式容量测量，不能当作完整栈性能数据。

## 2026-12-02 的待执行状态（历史记录）

截至 2026-12-02，未检测到运行中的 PostgreSQL、Redis 或可用 Docker CLI，故当时未运行完整栈的 100 用户压测、真实退款账本验收或供应商小并发测试，也未运行完整 24 用例 Ragas。下文补充后续用户实验的已归档结果。

直接执行 [第四周验收手册](WEEK4_ACCEPTANCE.md)：独立库与数据目录 → 探针与回归 → Mock SSE → 退款夹具/压测/SQL 核验 → 故障恢复 → 真实 LLM 与 Ragas → 数据回填。

下载目录无 `.git` 元数据，未自动打 tag、提交或推送；没有删除既有临时文件、运行时数据库或用户密钥。

## 2026-12-12 归档结果复核

本次读取用户已完成的实验文件，不重新调用模型、不修改原始评分。第十二步完整 Ragas 评测通过；
日志中最后一次 APIConnectionError 在重试后恢复，最终报告已成功生成。

### Ragas：完整性与来源

- 两种模式各 24 个唯一题目，问题与参考答案列表一致；生成阶段 `pipeline_complete=true`。
- 共 192 项评分，baseline 与 hybrid_rerank 各 96 项；逐题结果与评分断点完全一致，均分与汇总一致。
- `ScoreProgress` 身份指纹校验通过，回答、上下文、评审模型与 Embedding 对应一致。
- 生成/评审模型均为 `openai/gpt-oss-120b`；Embedding 为 `all-MiniLM-L6-v2`。索引清单、题集指纹和生成配置已记录；本轮不是旧答案导入实验。
- 2026-12-10 开始生成，2026-12-12 完成评分。依据 [完整报告](../output/rag_w4_/report.md)、[结果与配置](../output/rag_w4_/results.json)、[评分断点](../output/rag_w4_/ragas_progress.json)。

| 指标 | 纯向量 | 混合精排 | 本轮差异 |
|---|---:|---:|---|
| Context Recall | 1.0000 | 1.0000 | 持平 |
| Context Precision | 0.8889 | 0.9653 | +7.64 个百分点 |
| Faithfulness | 0.8200 | 0.8792 | +5.91 个百分点 |
| Answer Relevancy | 0.6538 | 0.6475 | -0.0064 |
| 检索 P95（ms） | 39.5822 | 360.2944 | 约 9.10 倍 |

这里的评分是 24 用例、单次生成与评审的观察，不声称统计显著性或所有问题都改善。
按文档 ID 的切片精确度从 0.3611 降至 0.3472；端到端 P95 包含 API 节流和重试，不能当作正常服务延迟。

逐项范围检查按指标定义执行：Recall、Precision、Faithfulness 为 0..1；Answer Relevancy 基于余弦相似度，
允许 -1..1。本轮 baseline 的 rag-11 相关性为 -0.0422887，有限且位于余弦范围内，保留原值，不截断或删除。
这与 [Ragas 的相关性度量说明](https://docs.ragas.io/en/v0.3.3/concepts/metrics/available_metrics/answer_relevance/) 及本地 0.3.9 实现一致。

### 后端压测与模拟退款

| 实验 | 已核对结果 | 原始证据 |
|---|---|---|
| Mock SSE，100 用户、配置 60 秒 | 820 POST、0 失败、820 TTFT 样本；12.17 req/s；TTFT P50/P95 6400/9500ms，全流 P95 9900ms | [最终 CSV](benchmarks/w4_20261210_01/mock_chat_final_stats.csv)、[元数据](benchmarks/w4_20261210_01/mock_chat_metadata.json) |
| 退款冲突，100 用户、配置 60 秒 | 202 为 5 次，409 为 10979 次，其他失败为 0 | [最终 CSV](benchmarks/w4_20261210_01/refund_final_stats.csv)、[元数据](benchmarks/w4_20261210_01/refund_metadata.json) |
| 退款账本及重放 | 5 工单、5 决策、5 执行、0 重复，COMPLETED，同键重放 passed | [核验 JSON](benchmarks/w4_20261210_01/refunds-verified.json) |
| 真实模型，1 用户、配置 180 秒 | 9 POST、0 失败、9 TTFT；TTFT P50/P95 16/21s，全流 P50/P95 23/41s | [最终 CSV](benchmarks/real_chat_u1_20261210_151017_final_stats.csv)、[元数据](benchmarks/real_chat_u1_20261210_151017_metadata.json) |

两轮 Mock 的历史 CSV 均记录到 100 用户，元数据中 PostgreSQL、Redis、业务 SQLite、checkpoints 均为 ok。
QPS 只读取 POST，排除合成 TTFT；60 秒为配置时长，在途请求收尾会扩展实际统计窗口。
固定五单的 409 吞吐不能作为持续新增退款吞吐；资金执行仅为 SQL 模拟账本，不代表外部支付渠道验收。
真实模型 5 用户曾出现 429，仍未通过；单用户 9 样本分位数仅作初步结果。硬件与全部服务配置尚未独立归档。

本次未重新运行单元/基础设施测试，也不将这些结果视为对所有故障恢复步骤的重新执行。
README 已回填以上实测值，并以本轮 Ragas 结果替换历史旧答案重评数据。
