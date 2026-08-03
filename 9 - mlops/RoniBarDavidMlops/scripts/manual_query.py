"""Fire a single question at vLLM and print the SQL response.

Usage:
    uv run python scripts/manual_query.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.execution import execute_sql
from agent.schema import render_schema
from openai import OpenAI

QUESTIONS = [
    {"question": "How many male clients in 'Hl.m. Praha' district?", "db_id": "financial"},
    {"question": "What is the coordinates location of the circuits for Australian grand prix?", "db_id": "formula_1"},
    {"question": "List down Ajax's superpowers.", "db_id": "superhero"},
    {"question": "Calculate the percentage of carcinogenic molecules which contain the Chlorine element.", "db_id": "toxicology"},
    {"question": "What is the average fastest lap time in seconds for Lewis Hamilton in all the Formula_1 races?", "db_id": "formula_1"},
]

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

for q in QUESTIONS:
    schema = render_schema(q["db_id"])
    prompt = f"""Given the following database schema, write a SQL query to answer the question.
Return ONLY the SQL query, no explanation.

{schema}

Question: {q['question']}"""

    response = client.chat.completions.create(
        model="Qwen/Qwen3-30B-A3B-Instruct-2507",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0.0,
    )

    sql = response.choices[0].message.content.strip()
    result = execute_sql(q["db_id"], sql)

    print(f"\n{'='*60}")
    print(f"DB:       {q['db_id']}")
    print(f"Question: {q['question']}")
    print(f"SQL:\n{sql}")
    print(f"Result:\n{result.render()}")
    print(f"Tokens:   {response.usage.prompt_tokens} prompt / {response.usage.completion_tokens} completion")
