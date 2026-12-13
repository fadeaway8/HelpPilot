"""Async approval/refund nodes for the PostgreSQL backend."""
from langgraph.types import interrupt
from starlette.concurrency import run_in_threadpool

from app.core.refunds import RefundProblem, money
from helppilot import db


def refund_nodes(store, business_store=None):
    async def approval_node(state):
        action = state.get('proposed_action')
        if not action:
            return {'approval_decision': 'none'}
        if action.get('action') != 'issue_refund':
            raise RefundProblem('Unsupported sensitive action.', 422)
        thread_id = state['thread_id']
        order_id = action.get('order_id')

        if business_store is not None:
            row = await business_store.get_order(order_id)
            if row is None:
                def _legacy_order():
                    with db.get_conn() as conn:
                        r = conn.execute('SELECT customer_id, amount FROM orders WHERE id = ?', (order_id,)).fetchone()
                        return dict(r) if r else None
                row = await run_in_threadpool(_legacy_order)
            if row is None or row['customer_id'] != state.get('customer_id'):
                raise RefundProblem('Order does not belong to this customer.', 422)
            if money(action.get('amount')) > money(row['amount']):
                raise RefundProblem('Refund exceeds the order amount.', 422)
        else:
            def validate_order():
                with db.get_conn() as conn:
                    row = conn.execute('SELECT customer_id, amount FROM orders WHERE id = ?', (order_id,)).fetchone()
                if row is None or row['customer_id'] != state.get('customer_id'):
                    raise RefundProblem('Order does not belong to this customer.', 422)
                if money(action.get('amount')) > money(row['amount']):
                    raise RefundProblem('Refund exceeds the order amount.', 422)

            await run_in_threadpool(validate_order)
        ticket = await store.ensure_ticket(thread_id, order_id, action.get('amount'))
        approval_id = ticket['approval_id']
        if approval_id is None:
            if business_store is not None:
                approval_id = await business_store.record_approval(thread_id, 'issue_refund', action)
            else:
                approval_id = await run_in_threadpool(db.record_approval, thread_id, 'issue_refund', action)
            await store.bind_approval(thread_id, approval_id)
        # A later chat turn may propose the exact same refund again. Return its
        # prior outcome rather than creating an unapprovable second interrupt.
        already_answered = any(getattr(message, 'id', None) == f'refund-reply-{thread_id}'
                               for message in state.get('messages', []))
        if not (already_answered and ticket['status'] in ('COMPLETED', 'REJECTED')):
            # This stays unconditional on the original node's replay, even after
            # SQL decided it, so LangGraph can consume the saved resume value.
            interrupt({'type': 'approval_request', 'approval_id': approval_id,
                       'refund_ticket_id': ticket['id'], 'order_id': order_id,
                       'amount': float(ticket['amount']), 'action': 'issue_refund'})
        # Resume input only wakes the graph. The committed DB decision authorizes
        # execution; a fabricated Command(resume=True) cannot authorize a refund.
        ticket = await store.get_ticket(thread_id)
        if ticket['status'] not in ('PROCESSING', 'COMPLETED', 'REJECTED') or not ticket['action']:
            raise RefundProblem('Persist an approval decision before resuming the graph.')
        approved = ticket['action'] == 'approve'
        if business_store is not None:
            await business_store.decide_approval(approval_id, approved, ticket['approver_id'])
        else:
            await run_in_threadpool(db.decide_approval, approval_id, approved, ticket['approver_id'])
        return {'refund_ticket_id': ticket['id'], 'approval_decision': 'approved' if approved else 'rejected',
                'approval_reason': ticket['reason'], 'proposed_response': '', 'citations': [],
                'action_result': None if approved else {'status': 'refund_rejected', 'order_id': order_id}}

    async def refund_node(state):
        result, created = await store.execute_refund(state['thread_id'])
        if created:
            # Compatibility audit only. refund_executions is the atomic ledger.
            if business_store is not None:
                await business_store.log_action(
                    'issue_refund',
                    {'order_id': result['order_id'], 'amount': result['amount']},
                    result,
                    state['thread_id'],
                    state.get('customer_id'),
                )
            else:
                await run_in_threadpool(db.log_action, 'issue_refund',
                                        {'order_id': result['order_id'], 'amount': result['amount']}, result,
                                        state['thread_id'], state.get('customer_id'))
        return {'action_result': result}

    return approval_node, refund_node
