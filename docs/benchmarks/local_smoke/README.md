# 本地链路冒烟（非正式容量结论）

测试范围：真实 HTTP socket、FastAPI、Mock LangGraph、SQLite 检查点与业务持久化；**Redis PING 使用测试替身，没有运行 PostgreSQL**。5 用户，配置运行 10 秒，Mock 首片段等待 150ms、后续间隔 30ms。此目录的数字不得用于声称 PostgreSQL + Redis 的吞吐、退款安全或真实 LLM 延迟。

最终快照 `chat_final_stats.csv`：43 个 POST、43 个 TTFT 样本、0 失败；端点 4.54 req/s；TTFT P50 / P95 为 200 / 320 ms；全流 P95 为 790 ms。Locust 分位数为近似统计，样本小。详见 [生成的统计表](report.md) 和 [测试范围](scope.json)。

另外注入 HTTP 200、SSE error=429，`injected_error_final_stats.csv` 记录失败且进程返回 1，证明脚本没有把建流成功误判为对话成功。`*_metadata.json` 保存负载条件与退出码；其中健康状态来自测试替身环境，必须结合此范围说明阅读。周期 `*_stats.csv` 可能少于尾部最终快照，正式回填以 `*_final_stats.csv` 为准。

正式 PostgreSQL + Redis 的 100 用户实验、真实 Groq TTFT 和完整 Ragas 评测仍需按 [验收手册](../../WEEK4_ACCEPTANCE.md) 执行。
