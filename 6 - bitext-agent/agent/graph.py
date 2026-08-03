from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from agent.state import AgentState
from agent.router import router_node
from agent.nodes import (
    agent_node,
    tool_node,
    fallback_node,
    out_of_scope_node,
    should_continue,
    force_answer_node
)



def build_graph():
    """Build and compile the LangGraph ReAct agent graph.

    Graph flow:
        START → router → (out_of_scope | agent) → tools → agent → ... → END
    """
    graph = StateGraph(AgentState)
    conn = sqlite3.connect("memory.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    # ── Nodes ──────────────────────────────────────────────────────────────────
    graph.add_node("router", router_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("fallback", fallback_node)
    graph.add_node("out_of_scope", out_of_scope_node)
    graph.add_node("force_answer", force_answer_node)
    graph.add_edge("force_answer", END)

    # ── Edges ──────────────────────────────────────────────────────────────────

    # Entry point
    graph.add_edge(START, "router")

    # Router decides where to go
    graph.add_conditional_edges(
        "router",
        lambda state: state["query_type"],
        {
            "structured": "agent",
            "unstructured": "agent",
            "out_of_scope": "out_of_scope",
        }
    )

    # Agent decides what to do next
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "fallback": "fallback",
            "force_answer": "force_answer",  # ← add this
            "end": END,
        }
    )

    # After tools always go back to agent
    graph.add_edge("tools", "agent")

    # Terminal nodes
    graph.add_edge("out_of_scope", END)
    graph.add_edge("fallback", END)

    return graph.compile(checkpointer=checkpointer)


# Singleton — import this everywhere
agent_graph = build_graph()
# from langgraph.graph import StateGraph, END
#
# from agent.state import AgentState
# from agent.router import route_query
# from data_layer.loader import load_data
# from tools.tools import count_rows, filter_by_intent, sample_rows
#
#
# df = load_data()
#
#
# def structured_node(state):
#     q = state["query"].lower()
#
#     if "refund" in q:
#         filtered = filter_by_intent(df, "get_refund")
#         state["answer"] = str(count_rows(filtered))
#         state["steps"].append("count refund requests")
#
#     elif "examples" in q or "show" in q:
#         filtered = filter_by_intent(df, "shipping")
#         state["answer"] = filtered.head(3).to_string()
#         state["steps"].append("show examples shipping")
#
#     return state
#
#
# def unstructured_node(state):
#     sample = sample_rows(df, 10)
#     state["answer"] = "Summary:\n" + sample["agent_response"].str[:200].to_string()
#     state["steps"].append("summarized sample data")
#     return state
#
#
# def oos_node(state):
#     state["answer"] = "Sorry, this question is out of scope."
#     state["steps"].append("declined OOS query")
#     return state
#
#
# def build_graph():
#     graph = StateGraph(AgentState)
#
#     graph.add_node("router", route_query)
#     graph.set_entry_point("router")
#
#     graph.add_conditional_edges(
#         "router",
#         lambda s: s["route"],
#         {
#             "structured": "structured",
#             "unstructured": "unstructured",
#             "out_of_scope": "oos",
#         }
#     )
#
#     graph.add_node("structured", structured_node)
#     graph.add_node("unstructured", unstructured_node)
#     graph.add_node("oos", oos_node)
#
#     graph.add_edge("structured", END)
#     graph.add_edge("unstructured", END)
#     graph.add_edge("oos", END)
#
#     return graph.compile()