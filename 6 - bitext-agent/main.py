from langchain_core.messages import HumanMessage
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text
from agent.graph import agent_graph
import argparse

console = Console()

parser = argparse.ArgumentParser()
parser.add_argument("--session", default="default")
args = parser.parse_args()

session_id = args.session

def print_reasoning_steps(events: list) -> None:
    """Print tool calls and observations from the agent's reasoning steps."""
    for event in events:
        # Tool calls made by the agent
        if "agent" in event:
            messages = event["agent"].get("messages", [])
            for msg in messages:
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        console.print(Panel(
                            f"[bold cyan]Tool:[/bold cyan] {tc['name']}\n"
                            f"[bold cyan]Args:[/bold cyan] {tc['args']}",
                            title="🔧 Tool Call",
                            border_style="cyan",
                        ))

        # Tool observations
        if "tools" in event:
            messages = event["tools"].get("messages", [])
            for msg in messages:
                content = str(msg.content)
                preview = content[:300] + "..." if len(content) > 300 else content
                console.print(Panel(
                    f"[bold green]{preview}[/bold green]",
                    title="📊 Observation",
                    border_style="green",
                ))

        # Router decision
        if "router" in event:
            query_type = event["router"].get("query_type", "")
            color = {
                "structured": "blue",
                "unstructured": "magenta",
                "out_of_scope": "red",
            }.get(query_type, "white")
            console.print(f"\n[{color}]🔀 Routed as: {query_type}[/{color}]\n")
        if "force_answer" in event:
            messages = event["force_answer"].get("messages", [])
            for msg in messages:
                if hasattr(msg, "content") and msg.content:
                    pass  # will be shown in the Agent panel

def run_agent(query: str, session_id: str) -> str:
    """Run the agent graph on a query and return the final answer."""
    inputs = {"messages": [HumanMessage(content=query)]}

    events = []
    final_answer = ""
    config = {
        "configurable": {
            "thread_id": session_id
        }
    }
    for event in agent_graph.stream(
            inputs,
            config=config,
            stream_mode="updates"
    ):
        events.append(event)

        # Extract final answer from agent or terminal nodes
        for node_name in ("agent", "out_of_scope", "fallback", "force_answer"):
            if node_name in event:
                messages = event[node_name].get("messages", [])
                for msg in messages:
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        continue  # not a final answer, skip
                    if hasattr(msg, "content") and msg.content:
                        final_answer = msg.content

    print_reasoning_steps(events)
    return final_answer


def main() -> None:
    """Entry point for the CLI conversation loop."""
    console.print(Panel(
        "[bold]Bitext Customer Service Data Analyst Agent[/bold]\n"
        "Ask me anything about the dataset. Type [bold red]exit[/bold red] to quit.",
        border_style="bold blue",
    ))

    while True:
        console.print(Rule(style="dim"))
        try:
            query = console.input("[bold yellow]You:[/bold yellow] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            console.print("[dim]Goodbye![/dim]")
            break

        console.print()
        answer = run_agent(query, session_id)

        console.print(Panel(
            Text(answer, style="white"),
            title="🤖 Agent",
            border_style="bold blue",
        ))


if __name__ == "__main__":
    main()
# from agent.graph import build_graph
#
# def main():
#     app = build_graph()
#
#     print("Bitext Agent ready. Type 'exit' to stop.\n")
#
#     while True:
#         q = input("User: ")
#         if q.strip().lower() == "exit":
#             break
#
#         result = app.invoke({
#             "query": q,
#             "steps": []
#         })
#
#         print("\nAnswer:", result["answer"])
#         print("\nSteps:")
#         for s in result["steps"]:
#             print("-", s)
#         print("\n" + "-" * 40)
#
# if __name__ == "__main__":
#     main()