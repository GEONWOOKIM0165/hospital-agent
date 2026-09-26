"""LangGraph Studio / LangGraph API entry point (see ``langgraph.json``).

Compiled *without* a checkpointer: the LangGraph API server supplies its own persistence.
Importing this module needs no network access and no API keys (degraded mode without them).
"""

from main.langgraph_workflow import build_graph

graph = build_graph()

__all__ = ["graph"]
