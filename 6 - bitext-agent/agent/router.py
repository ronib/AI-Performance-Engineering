# def route_query(state):
#     q = state["query"].lower()
#
#     if any(x in q for x in ["who is", "poem", "capital", "movie"]):
#         route = "out_of_scope"
#     elif any(x in q for x in ["how many", "distribution", "show", "examples", "what"]):
#         route = "structured"
#     else:
#         route = "unstructured"
#
#     state["route"] = route
#     state["steps"].append(f"routed -> {route}")
#     return state

from langchain_openai import ChatOpenAI
from agent.state import AgentState
from config import ROUTER_MODEL, NEBIUS_API_KEY, NEBIUS_BASE_URL

# ── Router LLM ─────────────────────────────────────────────────────────────────

_router_llm = ChatOpenAI(
    model=ROUTER_MODEL,
    api_key=NEBIUS_API_KEY,
    base_url=NEBIUS_BASE_URL,
    temperature=0,
)

# ── Prompt ─────────────────────────────────────────────────────────────────────

ROUTER_PROMPT = """You are a query classifier for a customer service data analyst agent.
The agent has access to a dataset of customer support conversations.

Classify the user query into exactly one of these three categories:

- structured: questions with concrete, data-driven answers about the dataset.
  Examples: "How many refund requests?", "What categories exist?", "Show me 3 examples from SHIPPING"

- unstructured: open-ended questions requiring summarization or analysis of the dataset.
  Examples: "Summarize the FEEDBACK category", "How do agents respond to cancellation requests?"

- out_of_scope: questions unrelated to the dataset.
  Examples: "Who won the 2024 Champions League?", "Write me a poem", "What is the capital of France?"

Respond with exactly one word: structured, unstructured, or out_of_scope.
No explanation, no punctuation, just the single word."""


# ── Router Node ────────────────────────────────────────────────────────────────

def router_node(state: AgentState) -> dict:
    """Classify the incoming query and set query_type in state.

    Routes to:
    - structured: for data-driven questions
    - unstructured: for open-ended summarization questions
    - out_of_scope: for questions unrelated to the dataset
    """
    last_message = state["messages"][-1].content
    response = _router_llm.invoke(
        f"{ROUTER_PROMPT}\n\nUser query: {last_message}"
    )
    query_type = response.content.strip().lower()

    # Fallback if model returns unexpected value
    if query_type not in ("structured", "unstructured", "out_of_scope"):
        query_type = "structured"

    return {"query_type": query_type, "iterations": 0}