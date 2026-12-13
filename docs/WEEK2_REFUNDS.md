# 第 2 周：异步退款审批与最终一致性

退款接口采用“同步提交 PROCESSING 决定 → 202 Accepted → 后台快路径 → 定时扫表补偿”。PostgreSQL 中的工单和幂等请求记录就是持久队列，内存任务只是加速执行。当前退款与发送仍为模拟副作用。

## 接口行为

`POST /api/v1/refund/approve`，请求保持不变：

```http
POST /api/v1/refund/approve
Content-Type: application/json
X-Idempotency-Key: 72b63f4c2acb4bda85840358768348bf

{"thread_id":"refund_001","action":"approve","approver_id":"staff_001","reason":"Carrier confirmed loss"}
```

拒绝使用 `action: reject`。幂等键必须为 1–64 个非空白字符；指纹绑定规范化后的 thread_id、action、approver_id、reason。同键修改任一内容返回 409，同一工单换键重新决定也返回 409。

首次受理提交数据库后立即返回 **202**，附 `Location: /api/v1/refund/{thread_id}`、`Retry-After: 2`：

```json
{"status":"PROCESSING","thread_id":"refund_001","final_reply":null,"message":"Decision accepted; processing asynchronously."}
```

| 请求结果 | HTTP | 行为 |
|---|---|---|
| 首次受理 | 202 | 决定、请求指纹和 PROCESSING 作业已原子落库，随后尝试投递后台任务 |
| 原键原请求仍在处理 | 202 | 返回 PROCESSING；不会覆盖动作、重置重试次数或绕过退避 |
| 原请求已完成 | 200 | 返回保存的 COMPLETED/REJECTED 结果，不执行图 |
| 原请求重试耗尽 | 200 | 返回保存的 FAILED 结果，提示人工核对，不自动重新执行 |
| 工单不存在 | 404 | 不产生审批副作用 |
| 内容冲突、其他键已决定或短锁占用 | 409 | 刷新状态，保持原请求与原键 |
| 参数不合法 | 422 | 修改参数；已受理请求不可改用同键提交不同内容 |
| 受理依赖不可用或提交结果未知 | 503 | 使用完全相同的请求与原键重试 |

`GET /api/v1/refund/{thread_id}` 提供轮询结果：

```json
{"thread_id":"refund_001","status":"PROCESSING","action":"approve","retry_count":0,"last_error":null,"manual_review_required":false,"final_reply":null}
```

终态为 `COMPLETED`、`REJECTED`、`FAILED`。最后一种表示自动恢复停止，并不保证尚未退款；必须先核对执行凭证。只有完整图、最终回复和所需执行凭证验证通过后才保存 DONE 与成功响应。

两个历史审批路径 `/api/v1/approvals/{id}/decision`、`/v1/approvals/{id}/decision` 在 PostgreSQL 模式也返回上述 202/200 语义，使用稳定的 `legacy-approval-{approval_id}` 键。原有 SQLite 演示模式继续使用第 1 周同步审批，新退款接口需要 PostgreSQL。

## 状态机与事务边界

```mermaid
flowchart TD
  A[PENDING / 人审中断] --> B[短 Redis 锁 + 请求记录 + 版本 CAS]
  B --> C[PROCESSING 已提交 / HTTP 202]
  C --> D[有界后台快路径]
  C --> E[定时扫描到期作业]
  D --> F[PostgreSQL 会话互斥 + token 租约抢占]
  E --> F
  F --> G[恢复原 thread_id 的真实审批图]
  G --> H{核对图、回复与退款凭证}
  H -->|同意完成| I[COMPLETED + 请求 DONE + 响应原子提交]
  H -->|拒绝完成| J[REJECTED + 请求 DONE + 响应原子提交]
  H -->|失败未超限| K[PROCESSING + retry_count + 指数退避]
  K --> E
  H -->|失败达到上限| L[FAILED + 保存结果 + 人工核对]
```

| 存储 | 作用 |
|---|---|
| `refund_tickets` | 会话、订单、幂等键唯一；NUMERIC 金额、状态、version、原动作、原因、retry_count、next_attempt_at、lease_owner、lease_until、last_error |
| `refund_requests` | 幂等键主键、thread_id 唯一；不可变请求指纹、PROCESSING/DONE/FAILED、最终 JSON 结果 |
| `refund_executions` | order_id 主键、thread_id 唯一；模拟退款执行与凭证同事务提交 |
| SQLite `refund_replies` | 每会话一条；最终回复、responses 与模拟 send_reply 日志原子提交，重放不重复发送 |

受理事务写入请求记录，并通过 `WHERE status='PENDING' AND version=:version` 将工单更新为 PROCESSING、version 加一。CAS 或唯一约束失败时整个事务回滚，不能留下占用键的孤立请求。

退款执行节点只写唯一执行凭证，工单仍为 PROCESSING；随后 Worker 在确认图已完成后，通过同一事务写工单终态、version 加一、请求 DONE、最终响应。正常成功版本仍为 `1 → 2 → 3`。

每个会话一张工单、每个订单最多一次退款（包括拒绝过的订单）。分次退款、多币种、再次申请须另行扩展业务模型。

## 并发和重试

受理使用 `lock:refund:accept:{thread_hash}`，UUID token、NX、EX 5 秒，Lua 比较 token 后删除。锁内仅进行请求/工单/检查点的数据库只读核对并提交业务事务，不执行 LangGraph 节点、模型或支付调用。同一工单的检查点预检也串行化，避免重复点击同时进行多份快照反序列化；最终竞争由数据库 CAS/唯一约束裁决。

Worker 不持有长 Redis 锁。它使用与聊天/重试相同的 PostgreSQL 会话写入互斥，随后原子抢占带 token 的持久租约。更新终态、失败计数和释放租约都需要匹配 owner token。即使租约过期，另一个 Worker 也无法在旧 Worker 仍持有图互斥时进入同一图。

每进程 Worker 数量有上限，快路径、扫表共用同一个本地任务集合并按 thread_id 去重。容量满时保留数据库作业，交给后续扫描，不无限创建协程。不同进程重复扫描同一行不会导致重复执行。

默认扫描间隔 30 秒，首次受理丢失快路径的作业 120 秒后到期。失败后按 30、60、120…秒退避，三次失败后进入 FAILED。单次任务超时计为失败。正常关闭先停止扫表、等待已追踪任务，超时取消并释放租约；强制进程退出后等待持久租约过期补偿。

## LangGraph 恢复与故障窗口

此图使用动态 `interrupt()`，节点名为 `approval/refund/respond`。Worker 从数据库读取原审批决定，resume 载荷仅用于唤醒，无法单独授权 PENDING 工单退款。

| 中断窗口 | 恢复方式 |
|---|---|
| 决定提交后、create_task 前崩溃 | 行已是 PROCESSING，扫描器无需客户端重试即可接管 |
| 首次等待人审 | `Command(resume=...)` 恢复同一个 thread_id |
| approval 已消费 resume 后异常 | `ainvoke(None)` 复用检查点中的恢复值；同时检查 next 和 tasks.error，不能仅凭 next 为空判断完成 |
| 退款凭证已提交、节点检查点未保存 | 节点重放读取原凭证，不再次记账 |
| 回复提交后、节点检查点未保存 | 读取 SQLite 原回复凭证，不重复模拟发送 |
| 图完成后、最终业务事务前崩溃 | 根据完成检查点和执行凭证补写终态，不重新执行图 |
| 最终事务提交、客户端未收到响应 | 同键原请求返回保存的 200 |
| Worker 崩溃、租约未释放 | 到期后新进程扫描恢复；旧 token 不能更新新 owner 的状态 |

PROCESSING 会话返回 `processing_refund`，不再显示可审批按钮；FAILED 会话返回 `refund_failed`。两者均禁止追加新聊天覆盖待恢复检查点，审批队列也不再显示已受理工单。

## 配置与升级

```dotenv
DB_URI=postgresql://admin:password123@127.0.0.1:5432/helppilot?sslmode=disable
REDIS_URL=redis://127.0.0.1:6379/0
DB_POOL_MAX_SIZE=20
DB_POOL_TIMEOUT=30
REFUND_SWEEP_INTERVAL=30
REFUND_RECOVERY_DELAY=120
REFUND_RETRY_DELAY=30
REFUND_ATTEMPT_TIMEOUT=60
REFUND_LEASE_SECONDS=120
REFUND_MAX_RETRIES=3
REFUND_WORKER_CONCURRENCY=4
REFUND_SWEEP_BATCH_SIZE=20
```

租约时间必须大于单次执行超时。Worker 并发数最多取连接池大小的一半，以保留检查点容量。API、Worker 的进程退出等待沿用 STREAM_SHUTDOWN_TIMEOUT。

升级时先停止全部旧版本 worker，再启动新版本。启动会事务迁移旧表：保留 DONE 和原响应，将旧 APPROVED 或已写业务终态但请求仍 PROCESSING 的行转为可补偿作业，补齐原动作。迁移版本保存在 `refund_schema_migrations`，完成后其他 worker 跳过重复 DDL。不清空已有记录，不依赖 Docker 首次初始化脚本。

LangGraph 检查点建表使用兼容并发索引迁移的会话锁与非阻塞轮询，退款表升级使用独立事务级 advisory lock，支持多 worker 空库启动。

```powershell
uv sync --locked
docker compose up -d --wait
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 2 --loop app.core.persistence:selector_loop_factory
```

多个 worker 必须共享 PostgreSQL、Redis 和业务 SQLite 数据目录。跨机器部署需要迁移现有 SQLite 客户/订单/回复存储。Streamlit 同步演示仍属第 1 周流程，不作为本方案的审批入口。

## 验收

先通过真实聊天或验收工单准备工具获取新的 PENDING 工单。模型可用时让 `/api/v1/threads/{id}/messages` 产生真实审批中断；Groq 不可用时可明确使用测试工单：

```powershell
$testDatabase = 'helppilot_w2_20261201_111257'
$fixtureJson = & .\.venv\Scripts\python.exe scripts/prepare_refund_acceptance.py --database $testDatabase --data-dir "tmp\$testDatabase"
if ($LASTEXITCODE -ne 0) { throw '验收工单准备失败' }
$threadId = ($fixtureJson | ConvertFrom-Json).thread_id
.\.venv\Scripts\python.exe scripts/check_refund_concurrency.py --thread-id $threadId --poll-timeout 180
```

使用实际测试库与运行中 API 相同的目录。准备工具仅允许专用测试库及项目 tmp/ 目录，每次创建新订单/新会话、执行真实 approval 节点到中断，不调用模型或决定审批。

新版脚本预期 **1 个 202、9 个 409**；原键重试允许处理中的 202 或已完成的 200；轮询终态后再次验证同键结果始终是相同的 200。localhost 请求绕过环境代理，避免为 Groq 配置的代理影响本机 API。

```sql
SELECT t.thread_id,t.status,t.version,t.action,t.retry_count,r.state AS request_state,
       (SELECT COUNT(*) FROM refund_executions e WHERE e.thread_id=t.thread_id) AS execution_count
FROM refund_tickets t LEFT JOIN refund_requests r ON r.thread_id=t.thread_id;
-- 同意完成：COMPLETED / 3 / approve / DONE / 1
-- 拒绝完成：REJECTED / 3 / reject / DONE / 0
```

```powershell
$env:TEST_POSTGRES_URI='postgresql://admin:password123@127.0.0.1:5432/helppilot_test?sslmode=disable'
$env:TEST_REDIS_URL='redis://127.0.0.1:6379/15'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

真实集成测试使用独立测试库，不调用真实模型。覆盖 202 不等待长任务、Redis 短锁释放、同键冲突、丢失快路径后的重启扫表、重复 Worker、租约过期、执行/回复后崩溃、空 next 错误任务、退避与 FAILED、优雅退出、数据库瞬断、旧表升级及真实 HTTP 并发脚本。

## 人工介入与真实支付接入

FAILED 表示自动恢复停止，不表示资金副作用未发生。先查 `refund_executions`、检查点及请求记录，排除损坏或外部支付状态不明，再由运维在维护窗口恢复原作业。保留原键/原动作，不删除凭证、不回退 PENDING。人工恢复可在锁住目标工单的事务中，将 FAILED 改回 PROCESSING、version 加一、重试计数归零、清空租约、next_attempt_at 设为 NOW()，并把对应请求 FAILED 改为 PROCESSING、response 清空。此步骤需核对后执行，当前没有公开的自动重置接口。

当前模拟退款依靠唯一凭证事务实现只记账一次；真实支付 HTTP 无法和本地数据库共享事务，需要支付方支持稳定的订单退款幂等键和按键查询。超时先查询支付结果，再补偿；可配合事务 outbox/独立恢复进程。真实发送同样需要 outbox/接收方幂等。不能将内存 create_task 或一个 Redis TTL 当作真实资金 exactly-once 保证。

实现依据：[LangGraph 动态中断及重放](https://docs.langchain.com/oss/python/langgraph/interrupts)、[PostgreSQL SELECT 与并发锁](https://www.postgresql.org/docs/16/sql-select.html)。
