"""Prompt templates for the agent nodes.

The GENERATE_SQL_* prompts are consumed by the worked-example
`generate_sql_node` in graph.py via `.format(schema=..., question=...)`, so
keep those placeholders intact. The VERIFY_* and REVISE_* prompts are yours to
design alongside their nodes - pick whatever placeholders your nodes pass in.

Filling these in is part of Phase 3.
"""

GENERATE_SQL_SYSTEM = (
    "You are a SQL expert. Given a database schema and a question, write a single valid SQLite query that answers the question. "
    "Output only the SQL query inside a ```sql ... ``` code block. No explanation."
)

# Available placeholders: {schema}, {question}
GENERATE_SQL_USER = "Schema:\n{schema}\n\nQuestion: {question}\n\nWrite the SQL query."


VERIFY_SYSTEM = (
    "You are a SQL result verifier. Given a question, the SQL that was run, and the execution result, "
    "decide whether the result plausibly answers the question. "
    "Flag as not ok if any of these are true:\n"
    "- The result is an error\n"
    "- The result has zero rows and the question implies rows should exist (e.g. 'how many', 'list', 'what is')\n"
    "- A COUNT query returns 0 when the question implies a non-zero answer\n"
    "- The result has duplicate rows that should be distinct\n"
    "- The columns returned do not match what the question asked for\n"
    "Respond with JSON only, no prose: {{\"ok\": true or false, \"issue\": \"reason if not ok, else empty string\"}}"
)

VERIFY_USER = "Question: {question}\n\nSQL: {sql}\n\nResult: {result}\n\nDoes the result plausibly answer the question?"


REVISE_SYSTEM = (
    "You are a SQL expert. A previous SQL query failed to correctly answer a question. "
    "Given the original question, the failing SQL, its result, and the reason it failed, write a corrected SQL query. "
    "Output only the SQL query inside a ```sql ... ``` code block. No explanation."
)

REVISE_USER = (
    "Question: {question}\n\n"
    "Schema:\n{schema}\n\n"
    "Previous SQL:\n{sql}\n\n"
    "Result:\n{result}\n\n"
    "Issue: {issue}\n\n"
    "Write a corrected SQL query. Common fixes to consider:\n"
    "- String comparisons may be case-sensitive: try uppercase/lowercase variants (e.g. 'M' vs 'm', 'Male' vs 'male')\n"
    "- Add DISTINCT if duplicate rows are returned\n"
    "- Check JOIN conditions and column names match the schema exactly\n"
    "- If COUNT returns 0, the filter values may not match the actual data\n"
    "Try a meaningfully different approach from the previous SQL."
)
