from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langgraph.prebuilt import ToolNode
from agent.state import AgentState
from tools.registry import ALL_TOOLS
from config import AGENT_MODEL, NEBIUS_API_KEY, NEBIUS_BASE_URL, MAX_ITERATIONS

# ── Agent LLM ──────────────────────────────────────────────────────────────────

_agent_llm = ChatOpenAI(
    model=AGENT_MODEL,
    api_key=NEBIUS_API_KEY,
    base_url=NEBIUS_BASE_URL,
    temperature=0,
).bind_tools(ALL_TOOLS)

_plain_llm = ChatOpenAI(
    model=AGENT_MODEL,
    api_key=NEBIUS_API_KEY,
    base_url=NEBIUS_BASE_URL,
    temperature=0,
)  #

# ── System Prompt ──────────────────────────────────────────────────────────────

AGENT_SYSTEM_PROMPT = """You are a data analyst agent for the Bitext Customer Service dataset.
The dataset contains customer support conversations with the following columns:
- instruction: the customer's message
- category: high-level category (e.g. ORDER, ACCOUNT, SHIPPING, FEEDBACK, CANCELLATION)
- intent: specific intent (e.g. cancel_order, get_refund, track_order)
- response: the agent's reply

You have access to tools to query and analyze this dataset.
Always use the tools to answer questions — never make up data or answer from general knowledge.
If you need multiple steps to answer a question, chain the tools together.
When you have enough information, provide a clear and concise final answer.
"When a tool returns a result, use it immediately to answer. Never call the same tool with the same arguments twice."
"""


# ── Nodes ──────────────────────────────────────────────────────────────────────

def agent_node(state: AgentState) -> dict:
    """Core reasoning node. The LLM decides which tool to call or produces a final answer."""
    messages = [SystemMessage(content=AGENT_SYSTEM_PROMPT)] + state["messages"]
    response = _agent_llm.invoke(messages)
    return {
        "messages": [response],
        "iterations": state["iterations"] + 1,
    }


def fallback_node(state: AgentState) -> dict:
    """Returns a graceful message when max iterations is reached without a final answer."""
    message = AIMessage(
        content=(
            "I was unable to produce a complete answer within the allowed number of steps. "
            "Please try rephrasing your question or breaking it into smaller parts."
        )
    )
    return {"messages": [message]}


def out_of_scope_node(state: AgentState) -> dict:
    """Returns a polite decline for questions unrelated to the dataset."""
    message = AIMessage(
        content=(
            "I'm a data analyst agent for the Bitext Customer Service dataset. "
            "I can only answer questions about this dataset. "
            "Your question appears to be outside my scope — please ask me something about the data."
        )
    )
    return {"messages": [message]}


# ── Tool Node ──────────────────────────────────────────────────────────────────

tool_node = ToolNode(ALL_TOOLS)


# ── Edge Logic ─────────────────────────────────────────────────────────────────

def should_continue(state: AgentState) -> str:
    """Decide what happens after the agent node runs.

    Returns:
        - 'tools': if the LLM emitted a tool call
        - 'fallback': if max iterations reached
        - 'end': if the LLM produced a final answer
    """
    last_message = state["messages"][-1]

    if state["iterations"] >= MAX_ITERATIONS:
        return "fallback"

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        # Detect duplicate — same tool + same args as any previous call
        current_call = last_message.tool_calls[0]
        for msg in state["messages"][:-1]:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                if (msg.tool_calls[0]["name"] == current_call["name"] and
                        msg.tool_calls[0]["args"] == current_call["args"]):
                    return "force_answer"
        return "tools"

    return "end"

def force_answer_node(state: AgentState) -> dict:
    """Forces the LLM to produce a final answer from the existing tool observations."""
    messages = [SystemMessage(content=AGENT_SYSTEM_PROMPT)] + state["messages"]
    messages.append(HumanMessage(content="Based on the tool results above, provide a clear and concise final answer now. Do not call any more tools."))
    response = _plain_llm.invoke(messages)
    return {"messages": [response]}