from pydantic import BaseModel, Field
from langchain_core.tools import tool
from data_layer.loader import get_dataframe


# ── Input Schemas ──────────────────────────────────────────────────────────────

class GetCategorySamplesInput(BaseModel):
    category: str = Field(description="The category name to fetch samples for, e.g. 'FEEDBACK'")
    n: int = Field(default=30, description="Number of samples to fetch for summarization")


class GetAgentResponsesInput(BaseModel):
    intent: str = Field(description="The intent to fetch agent responses for, e.g. 'cancel_order'")
    n: int = Field(default=30, description="Number of responses to fetch for summarization")


class SearchKeywordInput(BaseModel):
    keyword: str = Field(description="Keyword or phrase to search for in customer messages, e.g. 'refund', 'money back'")
    n: int = Field(default=10, description="Number of matching examples to return")


# ── Tools ──────────────────────────────────────────────────────────────────────

@tool(args_schema=GetCategorySamplesInput)
def get_category_samples_for_summary(category: str, n: int = 30) -> list[dict]:
    """Fetch a sample of customer messages and agent responses from a specific category.
    Use this for open-ended questions like 'summarize the FEEDBACK category' or
    'what kinds of issues appear in SHIPPING'. Returns raw text for the LLM to summarize."""
    df = get_dataframe()
    filtered = df[df["category"].str.upper() == category.upper()]
    if filtered.empty:
        return [{"error": f"No category found matching '{category}'"}]
    return (
        df[["instruction", "intent", "response"]]
        .sample(min(n, len(filtered)))
        .to_dict(orient="records")
    )


@tool(args_schema=GetAgentResponsesInput)
def get_agent_responses_for_intent(intent: str, n: int = 30) -> list[dict]:
    """Fetch a sample of agent responses for a specific intent.
    Use this for questions like 'how do agents respond to cancellation requests' or
    'what do agents say when customers want a refund'. Returns raw text for the LLM to summarize."""
    df = get_dataframe()
    filtered = df[df["intent"].str.lower() == intent.lower()]
    if filtered.empty:
        return [{"error": f"No intent found matching '{intent}'"}]
    return (
        filtered[["instruction", "response"]]
        .sample(min(n, len(filtered)))
        .to_dict(orient="records")
    )


@tool(args_schema=SearchKeywordInput)
def search_by_keyword(keyword: str, n: int = 10) -> list[dict]:
    """Search for customer messages containing a specific keyword or phrase.
    Use this for vague or semantic queries like 'show me examples of people wanting their money back'
    or 'find messages about delivery problems'. Searches in the instruction column."""
    df = get_dataframe()
    mask = df["instruction"].str.contains(keyword, case=False, na=False)
    results = df[mask]
    if results.empty:
        return [{"error": f"No messages found containing '{keyword}'"}]
    return (
        results[["instruction", "intent", "category", "response"]]
        .head(n)
        .to_dict(orient="records")
    )