"""
test_mcp_server.py
Quick test runner for all tools registered in mcpserver/server.py.
Run from the project root:  python test_mcp_server.py
"""

import sys
import os
import traceback

# ── make sure project root is on the path ──────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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

# ── helpers ────────────────────────────────────────────────────────────────────

GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

passed = 0
failed = 0


def run(label: str, fn, *args, **kwargs):
    """Call fn(*args, **kwargs) and pretty-print the result."""
    global passed, failed
    print(f"\n{BOLD}{'─'*60}{RESET}")
    print(f"{BOLD}▶  {label}{RESET}")
    arg_display = ", ".join(
        [repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()]
    )
    print(f"   args: ({arg_display})")
    try:
        result = fn(*args, **kwargs)
        print(f"{GREEN}✓  OK{RESET}")
        # Truncate very long output so the console stays readable
        text = str(result)
        print(text[:600] + ("…[truncated]" if len(text) > 600 else ""))
        passed += 1
        return result
    except Exception as e:
        print(f"{RED}✗  FAILED — {e}{RESET}")
        traceback.print_exc()
        failed += 1
        return None


# ── structured tools ───────────────────────────────────────────────────────────

# 1. get_categories — expects no required args (adjust if yours differ)
cats_result = run("get_categories()", get_categories.func)

# 2. get_intents — try the first category returned, or fall back to a placeholder
first_cat = None
if cats_result:
    try:
        # result may be a list, dict, or string — adapt as needed
        if isinstance(cats_result, list) and cats_result:
            first_cat = cats_result[0]
        elif isinstance(cats_result, dict):
            first_cat = next(iter(cats_result))
    except Exception:
        pass

if first_cat:
    run(f"get_intents(category={first_cat!r})", get_intents.func, category=first_cat)
else:
    run("get_intents()  [no category arg]", get_intents.func)

# 3. count_rows — no args expected
run("count_rows()", count_rows.func)

# 4. get_examples — try with a first category if available, else no args
if first_cat:
    run(f"get_examples(category={first_cat!r})", get_examples.func, category=first_cat)
else:
    run("get_examples()", get_examples.func)

# 5. get_intent_distribution — requires a category
if first_cat:
    run(f"get_intent_distribution(category={first_cat!r})", get_intent_distribution.func, category=first_cat)
else:
    run("get_intent_distribution()", get_intent_distribution.func)


# ── unstructured tools ─────────────────────────────────────────────────────────

# 6. get_category_samples_for_summary
if first_cat:
    run(
        f"get_category_samples_for_summary(category={first_cat!r})",
        get_category_samples_for_summary.func,
        category=first_cat,
    )
else:
    run("get_category_samples_for_summary()", get_category_samples_for_summary.func)

# 7. get_agent_responses_for_intent — needs an intent; use a generic placeholder
run(
    "get_agent_responses_for_intent(intent='cancel_order')",
    get_agent_responses_for_intent.func,
    intent="cancel_order",
)

# 8. search_by_keyword
run(
    "search_by_keyword(keyword='refund')",
    search_by_keyword.func,
    keyword="refund",
)


# ── summary ────────────────────────────────────────────────────────────────────

print(f"\n{'═'*60}")
print(f"{BOLD}Results: {GREEN}{passed} passed{RESET}  {RED}{failed} failed{RESET}")
print(f"{'═'*60}\n")

if failed:
    sys.exit(1)