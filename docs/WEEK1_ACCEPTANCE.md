# 第 1 周后端验收记录

验收日期为 2026-11-26。环境为 Windows、Python 3.11、PostgreSQL 16.16、psycopg 3.3.9、FastAPI 0.165.0。

## 验收结果

| 项目 | 结果 |
|------|------|
| 回归与集成测试 | 28 项通过，包含两个真实 PostgreSQL 用例 |
| Compose 配置 | 官方 Compose v5.8.0 的 config 校验通过 |
| 实际 SSE | curl -N 收到 node、token、result 和 [DONE] |
| 问候消息 | 31 个 Token 帧，首帧 2.806 秒，完成 3.036 秒 |
| 退款消息 | 108 个 Token 帧，随后进入待审批状态 |
| 流式运行期间健康检查 | 问候运行 15.7 ms，退款运行 13.2 ms |
| API 进程重启 | 同一 thread_id 的消息和审批 ID 保留 |
| 退款模拟执行 | 审批前 0 次，批准后 1 次 |
| 重复审批 | HTTP 409 |
| 后续聊天 | 完成后保留 4 条会话消息 |
| 连接池释放 | 两个 PostgreSQL 用例均确认关闭 |
| 原有 Streamlit 入口 | 页面检查通过，异常数为 0 |
| 原有 Token 统计 | 实际流式调用记录 100 个 Token，模型归属正确 |

时延来自本次单次请求，供确认流式行为使用。退款首个草稿 Token 前还执行了订单查询和知识库检索。

## 配置与验证范围

PostgreSQL 验收使用项目缓存中的独立 PostgreSQL 16 实例和独立业务数据目录。验收后已关闭该实例。对应运行记录保存在本机的 .cache/week1-runtime/acceptance.json。

当前机器的 Docker Engine 无法连接，docker_engine 命名管道不存在。因此容器整栈启动、pgvector 初始化脚本和 Redis AOF 的容器内运行仍待 Docker 环境验收。Compose 文件、挂载路径和环境变量替换已通过官方工具校验。

本机 8000 端口已更新为异步后端。当前 .env 的 DB_URI 留空，演示服务使用异步 SQLite。配置 PostgreSQL DB_URI 并启动对应数据库后，lifespan 会创建连接池和检查点表，GET /health 会显示 postgres。

客户、订单、审批和会话归属使用 SQLite。PostgreSQL 接管 LangGraph 检查点。SSE Token 是带 draft 标记的 Solver 草稿，审核后的客户回复通过 result 或审批 REST 响应提供。
