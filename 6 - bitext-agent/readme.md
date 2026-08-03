# Bitext Customer Service Agent

### Name of Student: Roni Bar-David

A LangGraph-based ReAct agent that answers questions about the Bitext Customer Service dataset.

## Setup

### 1. Extract the repo
```bash
cd bitext-agent-roni-bardavid
```

### 2. Create a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Set up environment variables
```bash
cp .env.example .env
```
Edit `.env` and add your Nebius API key:
NEBIUS_API_KEY=your_key_here

### 4. Load csv data
There is no database. Run this jupiter notebook to download the data
```bash
scripts\download_data.ipynb
```
## Run CLI

```bash
python main.py
```

## Run MCP server

```bash
python mcpserver/server.py
```
### Connect a client (example using MCP CLI)
```bash
from fastmcp import Client
client = Client("http://localhost:8000")
result = client.call("search_by_keyword", {
    "keyword": "refund",
    "n": 3
})
print(result)
```
### test 
Run
```bash
python test_mcp.py
```

### Available tools via MCP
- get_categories:  List all categories in the dataset
- get_intents: List intents within a category 
- count_rows: Count rows, optionally filtered 
- get_examples: Fetch example rows 
- get_intent_distribution: Intent breakdown within a category 
- get_category_samples_for_summary: Fetch samples for summarization 
- get_agent_responses_for_intent: Fetch agent responses for an intent 
- search_by_keyword: Search customer messages by keyword

## Architecture Overview
LangGraph-based ReAct agent built around a modular tool layer over the Bitext Customer Service dataset. The agent routes queries into structured, unstructured, or out-of-scope paths, then uses dedicated tools to query or summarize the dataset. Tools are implemented as LangChain functions with Pydantic schemas and are reused both by the agent and exposed via a FastMCP server for external access. The MCP layer acts as a lightweight interface for calling dataset tools independently of the agent, enabling simple external clients to execute queries without embedding full reasoning logic.
## Model choice
- Router: Qwen/Qwen3-30B-A3B-Instruct-2507. Fast and cheap for simple 3-way classification
- Agent: meta-llama/Llama-3.3-70B-Instruct. Handles multi-step reasoning, tool chaining, and open-ended summarization reliably