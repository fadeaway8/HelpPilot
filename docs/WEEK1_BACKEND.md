# HelpPilot 第 1 周后端

> 本文记录第 1 周基线。PostgreSQL 模式的审批、并发和恢复行为已在[第 2 周退款指南](WEEK2_REFUNDS.md)扩展；当前实现以第 2 周说明为准。

本周提供异步 REST 接口、SSE、PostgreSQL 检查点和基础设施 Compose 配置。

## 模块

| 模块 | 职责 |
|------|------|
| `app/main.py` | FastAPI 入口、lifespan、异步 REST、SSE 和审批恢复 |
| `app/core/config.py` | 读取 `.env` 和连接池参数 |
| `app/core/persistence.py` | 异步连接池、检查点建表、连接关闭 |
| `app/agent/graph.py` | 向原有五节点业务图注入检查点 |
| `helppilot/api.py` | 原有 API 导入与启动入口的兼容导出 |
| `docker-compose.yml` | PostgreSQL 16 + pgvector、Redis 7、健康检查、持久卷 |

业务图使用原有 `interrupt()` 和 `Command(resume=...)` 完成审批。审批中断包含具体审批 ID，可通过审批接口批准或拒绝。LLM 在节点执行时创建，图在 FastAPI lifespan 中编译。

LangGraph 的检查点通过 `DB_URI` 存入 PostgreSQL。客户、订单、审批记录和会话归属使用 `HELPPILOT_DATA_DIR` 下的 SQLite。重启时需要使用相同的数据目录和检查点配置。已有 SQLite 会话标记为 `sqlite`，切换存储后可创建新会话；请求原存储类型不匹配的会话会得到 HTTP 409。

## 配置与启动

在现有虚拟环境中安装更新后的依赖。

```bash
uv pip install -r requirements.txt
```

首次配置可复制 `.env.example`，已有 `.env` 时补充以下参数，并保留自己的 Groq 密钥。

```dotenv
DB_URI=postgresql://admin:password123@127.0.0.1:5432/helppilot?sslmode=disable
DB_POOL_MAX_SIZE=20
DB_POOL_TIMEOUT=30
STREAM_SHUTDOWN_TIMEOUT=30
POSTGRES_USER=admin
POSTGRES_PASSWORD=password123
POSTGRES_DB=helppilot
POSTGRES_PORT=5432
REDIS_PORT=6379
```

数据库凭据、端口修改后，同时更新 `DB_URI`。数据库 URI 中的特殊字符采用 URL 编码。`DB_URI` 留空时启用异步 SQLite 检查点，便于本机开发。

```bash
docker compose up -d --wait
docker compose ps
```

首次初始化数据库时，PostgreSQL 会执行 `docker/postgres/init.sql` 启用 vector 扩展。LangGraph 检查点表在 API 启动时通过 `setup()` 初始化；当前实现用 PostgreSQL 会话级 advisory lock 串行化多 worker 的检查点迁移，并保持 autocommit 以支持并发索引迁移。连接池使用字典行工厂，lifespan 结束时关闭。

首次准备演示客户、订单和知识库时执行下面的命令。它会重置演示客户与订单，日常启动直接运行服务命令。

```bash
python -m helppilot.seed
```

Linux 启动命令如下。

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Windows 使用 Selector 事件循环以支持 psycopg 异步连接。

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --loop app.core.persistence:selector_loop_factory
```

打开 `http://127.0.0.1:8000/docs`。`GET /health` 返回 `checkpoint_backend: postgres` 时，服务正在使用 PostgreSQL 检查点。

## SSE 验收

Linux 可使用 `curl -N` 查看增量事件。

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"thread_id":"user_001","message":"你好，简单介绍一下你能提供哪些帮助。"}'
```

Windows PowerShell 可以先生成 UTF-8 请求文件，再交给 curl。

```powershell
$requestFile = Join-Path $env:TEMP 'helppilot-chat.json'
$body = @{thread_id='user_001'; message='你好，简单介绍一下你能提供哪些帮助。'} | ConvertTo-Json -Compress
[IO.File]::WriteAllText($requestFile, $body, [Text.UTF8Encoding]::new($false))
curl.exe -N -X POST http://127.0.0.1:8000/api/v1/chat/stream -H 'Content-Type: application/json' --data-binary "@$requestFile"
```

事件都使用 SSE 的 `data:` 帧。

| `type` | 内容 |
|--------|------|
| `node` | 当前执行节点 |
| `token` | Solver 的增量草稿，带 `draft: true` |
| `result` | 审核后的 `reply`、引用和会话状态 |
| `interrupt` | 待审批状态、审批 ID、拟退款信息 |
| `error` | 错误状态和可用的 `retry_after` |

流最后发送 `data: [DONE]`。空闲期间每 15 秒发送心跳注释，响应包含 `Cache-Control: no-cache` 和 `X-Accel-Buffering: no`。

草稿 Token 用于开发或坐席预览。客户最终回复使用 `result.reply` 或审批接口返回的 `reply`，其中包含原有审核、引用和脱敏结果。Triage 与 Reviewer 的模型输出仅在后端使用。

参数错误、会话冲突会在流开始前返回 HTTP 错误。流开始后的模型限流通过 `type: error` 和 `status: 429` 表达，客户端需要解析事件正文。

客户端断线后，已接受的运行继续执行至完成或审批中断，并释放会话锁。客户端可查询同一 `thread_id` 获取状态。本周恢复粒度为 LangGraph 节点检查点；SSE 事件重放属于后续协议扩展。

## 审批与重启恢复验收

1. 向 `/api/v1/chat/stream` 发送 `{"thread_id":"refund_001","message":"My package never arrived, order ORD-5001. I want a full refund."}`。
2. 确认收到 `interrupt`，记录 `approval.id`。
3. 停止并重新启动 API，使用相同的 `DB_URI` 和数据目录。
4. 调用 `GET /api/v1/threads/refund_001`，确认消息和 `waiting_approval` 状态存在。
5. 调用 `POST /api/v1/approvals/{approval_id}/decision`，提交 `{"approved":true,"decided_by":"staff"}`。拒绝时使用 `false`。
6. 再次查询会话，确认最终回复和审批结果。重复提交该审批会返回 HTTP 409。

`GET /api/v1/approvals` 提供当前检查点后端的 API 审批队列。原有 `/v1/...` REST 路径也可调用。

模型调用失败后，查询会话可见 `incomplete`。`POST /api/v1/threads/{thread_id}/retry` 从失败的 Triage、Solver 或 Reviewer 检查点继续。审批和发送副作用节点需要单独核对执行结果。

## 测试与运行范围

```bash
python -m unittest discover -s tests -v
```

真实 PostgreSQL 集成测试通过 `TEST_POSTGRES_URI` 启用。

```powershell
$env:TEST_POSTGRES_URI='postgresql://admin:password123@127.0.0.1:5432/helppilot?sslmode=disable'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

进程内按会话互斥，不同会话可以并行。当前启动使用一个 API worker。Redis 分布式锁与数据库退款幂等对应第 2 周改造。客户身份和审批人字段用于演示，登录鉴权需要后续接入。

Compose 的 pg_data 和 redis_data 卷用于保留基础设施数据。Redis 已配置 AOF，供下一周业务使用。
