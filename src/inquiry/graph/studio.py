"""Entry point for `langgraph dev` / LangGraph Studio (see langgraph.json).

The dev server supplies its own checkpointer and store, so this graph is compiled without
them. Provide the run context in Studio, e.g. {"user_id": "studio", "session_id": "s1"},
and the input {"turn_input": {"text": "I've had a headache for two days", "attachments": []}}.
"""

from inquiry.config import get_settings
from inquiry.graph.builder import build_graph
from inquiry.llm.client import GeminiClient

_settings = get_settings()
graph = build_graph(GeminiClient.from_settings(_settings), _settings).compile()
