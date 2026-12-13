-- Applied under the schema lock, including databases with existing volumes.
CREATE TABLE IF NOT EXISTS refund_tickets (
    id BIGSERIAL PRIMARY KEY,
    thread_id VARCHAR(64) NOT NULL UNIQUE,
    order_id VARCHAR(64) NOT NULL UNIQUE,
    amount NUMERIC(10, 2) NOT NULL CHECK (amount > 0),
    approval_id BIGINT,
    status VARCHAR(20) NOT NULL DEFAULT 'PENDING',
    version INT NOT NULL DEFAULT 1 CHECK (version > 0),
    idempotency_key VARCHAR(64) UNIQUE,
    approver_id VARCHAR(64),
    reason TEXT NOT NULL DEFAULT '',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_refund_status ON refund_tickets(status);

-- One decision per ticket. PROCESSING is a durable recovery job, not success.
CREATE TABLE IF NOT EXISTS refund_requests (
    idempotency_key VARCHAR(64) PRIMARY KEY,
    thread_id VARCHAR(64) NOT NULL UNIQUE REFERENCES refund_tickets(thread_id),
    request_hash CHAR(64) NOT NULL,
    action VARCHAR(10) NOT NULL CHECK (action IN ('approve', 'reject')),
    approver_id VARCHAR(64) NOT NULL,
    reason TEXT NOT NULL,
    state VARCHAR(16) NOT NULL DEFAULT 'PROCESSING',
    response JSONB,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- The simulated payment and its receipt commit together. A real payment provider
-- must accept the stable order-based idempotency key (see WEEK2_REFUNDS.md).
CREATE TABLE IF NOT EXISTS refund_executions (
    order_id VARCHAR(64) PRIMARY KEY REFERENCES refund_tickets(order_id),
    thread_id VARCHAR(64) NOT NULL UNIQUE REFERENCES refund_tickets(thread_id),
    amount NUMERIC(10, 2) NOT NULL CHECK (amount > 0),
    result JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE refund_tickets ADD COLUMN IF NOT EXISTS action VARCHAR(16);
ALTER TABLE refund_tickets ADD COLUMN IF NOT EXISTS retry_count INT NOT NULL DEFAULT 0 CHECK (retry_count >= 0);
ALTER TABLE refund_tickets ADD COLUMN IF NOT EXISTS next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
ALTER TABLE refund_tickets ADD COLUMN IF NOT EXISTS lease_owner VARCHAR(64);
ALTER TABLE refund_tickets ADD COLUMN IF NOT EXISTS lease_until TIMESTAMPTZ;
ALTER TABLE refund_tickets ADD COLUMN IF NOT EXISTS last_error TEXT;
ALTER TABLE refund_tickets DROP CONSTRAINT IF EXISTS refund_tickets_status_check;
ALTER TABLE refund_requests DROP CONSTRAINT IF EXISTS refund_requests_state_check;
ALTER TABLE refund_requests DROP CONSTRAINT IF EXISTS refund_requests_check;
UPDATE refund_tickets t SET action = r.action
FROM refund_requests r WHERE t.thread_id = r.thread_id AND t.action IS NULL;
-- Old decisions whose graph/response is unfinished become recoverable jobs.
UPDATE refund_tickets t SET status = 'PROCESSING', version = version + 1, next_attempt_at = NOW()
FROM refund_requests r
WHERE t.thread_id = r.thread_id AND r.state = 'PROCESSING' AND t.status IN ('APPROVED','REJECTED','COMPLETED');
UPDATE refund_tickets SET status = 'FAILED', last_error = 'MissingLegacyDecision', version = version + 1
WHERE status = 'APPROVED';
ALTER TABLE refund_tickets ADD CONSTRAINT refund_tickets_status_check
    CHECK (status IN ('PENDING','PROCESSING','COMPLETED','REJECTED','FAILED'));
ALTER TABLE refund_tickets DROP CONSTRAINT IF EXISTS refund_tickets_action_check;
ALTER TABLE refund_tickets ADD CONSTRAINT refund_tickets_action_check CHECK (action IN ('approve','reject'));
ALTER TABLE refund_requests ADD CONSTRAINT refund_requests_state_check CHECK (state IN ('PROCESSING','DONE','FAILED'));
ALTER TABLE refund_requests ADD CONSTRAINT refund_requests_check
    CHECK ((state IN ('DONE','FAILED')) = (response IS NOT NULL));
CREATE INDEX IF NOT EXISTS idx_refund_processing_due ON refund_tickets(next_attempt_at, updated_at)
    WHERE status = 'PROCESSING';

-- Simulated external payment gateway ledger keyed by order idempotency key.
CREATE TABLE IF NOT EXISTS payment_gateway_txns (
    idempotency_key VARCHAR(96) PRIMARY KEY,
    order_id        VARCHAR(64) NOT NULL UNIQUE,
    thread_id       VARCHAR(64) NOT NULL,
    amount          NUMERIC(10, 2) NOT NULL CHECK (amount > 0),
    status          VARCHAR(20) NOT NULL CHECK (status IN ('SUCCEEDED', 'FAILED')),
    result          JSONB NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
