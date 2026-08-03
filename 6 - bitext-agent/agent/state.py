from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import add_messages
from langchain_core.messages import AnyMessage


class AgentState(TypedDict):
    """State shared across all nodes in the agent graph."""
    messages: Annotated[list[AnyMessage], add_messages]  # full conversation history, tool calls, observations
    query_type: str    # "structured" | "unstructured" | "out_of_scope"
    iterations: int    # tracks current iteration count for max iterations fallback