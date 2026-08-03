import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastmcp import FastMCP
from tools.structured import (
    get_categories,
    get_intents,
    count_rows,
    get_examples,
    get_intent_distribution,
)
from tools.unstructured import (
    get_category_samples_for_summary,
    get_agent_responses_for_intent,
    search_by_keyword,
)

mcp = FastMCP("bitext-agent")


def _register_tools():
    """Register all agent tools with the MCP server."""
    for tool in [
        get_categories,
        get_intents,
        count_rows,
        get_examples,
        get_intent_distribution,
        get_category_samples_for_summary,
        get_agent_responses_for_intent,
        search_by_keyword,
    ]:
        # LangChain tools expose .func — the underlying Python function
        mcp.add_tool(tool.func)


_register_tools()


if __name__ == "__main__":
    mcp.run()