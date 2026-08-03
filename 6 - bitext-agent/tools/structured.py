from typing import Optional
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from data_layer.loader import get_dataframe


# ── Input Schemas ──────────────────────────────────────────────────────────────

class GetIntentsInput(BaseModel):
    category: str = Field(description="The category name to get intents for, e.g. 'ORDER'")


class CountRowsInput(BaseModel):
    category: Optional[str] = Field(default=None, description="Filter by category, e.g. 'ORDER'")
    intent: Optional[str] = Field(default=None, description="Filter by intent, e.g. 'cancel_order'")


class GetExamplesInput(BaseModel):
    category: Optional[str] = Field(default=None, description="Filter by category, e.g. 'ORDER'")
    intent: Optional[str] = Field(default=None, description="Filter by intent, e.g. 'cancel_order'")
    n: int = Field(default=3, description="Number of examples to return")


class GetIntentDistributionInput(BaseModel):
    category: str = Field(description="The category name to get intent distribution for, e.g. 'ACCOUNT'")


# ── Tools ──────────────────────────────────────────────────────────────────────

@tool
def get_categories() -> list[str]:
    """Get the list of all unique categories in the dataset.
    Use this when the user asks what categories exist."""
    df = get_dataframe()
    return sorted(df["category"].unique().tolist())


@tool(args_schema=GetIntentsInput)
def get_intents(category: str) -> list[str]:
    """Get all unique intents within a specific category.
    Use this when the user asks what intents or topics exist within a category."""
    df = get_dataframe()
    filtered = df[df["category"].str.upper() == category.upper()]
    if filtered.empty:
        return [f"No category found matching '{category}'"]
    return sorted(filtered["intent"].unique().tolist())


@tool(args_schema=CountRowsInput)
def count_rows(category: Optional[str] = None, intent: Optional[str] = None) -> int:
    """Count the number of rows in the dataset, optionally filtered by category and/or intent.
    Use this when the user asks how many requests, entries, or examples exist."""
    df = get_dataframe()
    if category:
        df = df[df["category"].str.upper() == category.upper()]
    if intent:
        df = df[df["intent"].str.lower() == intent.lower()]
    return len(df)


@tool(args_schema=GetExamplesInput)
def get_examples(
        category: Optional[str] = None,
        intent: Optional[str] = None,
        n: int = 3
) -> list[dict]:
    """Get example rows from the dataset, optionally filtered by category and/or intent.
    Use this when the user asks to see examples, samples, or instances of a category or intent.
    Returns instruction (customer message) and response (agent reply) pairs."""
    df = get_dataframe()
    if category:
        df = df[df["category"].str.upper() == category.upper()]
    if intent:
        df = df[df["intent"].str.lower() == intent.lower()]
    if df.empty:
        return [{"error": "No rows found for the given filters"}]
    return (
        df[["instruction", "intent", "category", "response"]]
        .sample(min(n, len(df)))
        .to_dict(orient="records")
    )


@tool(args_schema=GetIntentDistributionInput)
def get_intent_distribution(category: str) -> dict[str, int]:
    """Get the count of each intent within a specific category.
    Use this when the user asks about the distribution, breakdown, or frequency of intents in a category."""
    df = get_dataframe()
    filtered = df[df["category"].str.upper() == category.upper()]
    if filtered.empty:
        return {"error": f"No category found matching '{category}'"}
    return filtered["intent"].value_counts().to_dict()