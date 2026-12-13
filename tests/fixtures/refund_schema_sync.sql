-- Applied at each backend startup, including databases with existing volumes.
CREATE TABLE IF NOT EXISTS refund_tickets (
    id BIGSERIAL PRIMARY KEY,
    thread_id VARCHAR(64) NOT NULL UNIQUE,
    order_id VARCHAR(64) NOT NULL UNIQUE,
    amount NUMERIC(10, 2) NOT NULL CHECK (amount > 0),
    approval_id BIGINT,
    status VARCHAR(20) NOT NULL DEFAULT 'PENDING'
        CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED', 'COMPLETED')),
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
    state VARCHAR(16) NOT NULL DEFAULT 'PROCESSING' CHECK (state IN ('PROCESSING', 'DONE')),
    response JSONB,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK ((state = 'DONE') = (response IS NOT NULL))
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
