"""Inject the service-owned checkpointer and unified stores into the five-node graph."""
from helppilot import graph


def build_graph(checkpointer, refund_store=None, retriever=None, mock_settings=None, business_store=None):
    return graph.build_graph(
        checkpointer,
        refund_store=refund_store,
        retriever=retriever,
        mock_settings=mock_settings,
        business_store=business_store,
    )
