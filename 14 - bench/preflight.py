#!/usr/bin/env python3
"""Fast pre-flight: run every notebook cell EXCEPT the two official runs.

Both self-checks execute in seconds, so a typo in one of the ✏️ cells surfaces here
instead of 15 minutes into the GPU run. Does not touch the notebook itself.

    python preflight.py
"""
import sys
import nbformat

NOTEBOOK = "hw_l6_quant_serving.ipynb"
SKIP = {"c-q1-run", "c-q2-run", "96e56a81"}   # official runs + the post-run analysis

nb = nbformat.read(NOTEBOOK, as_version=4)
ns = {"__name__": "__main__"}

for cell in nb.cells:
    if cell.cell_type != "code":
        continue
    cell_id = cell.get("id", "")
    if cell_id in SKIP:
        print(f"-- skip {cell_id} (needs the GPU / the official run)")
        continue
    try:
        exec(compile(cell.source, f"<cell {cell_id}>", "exec"), ns)
    except Exception:
        print(f"\n!! cell {cell_id} FAILED\n", file=sys.stderr)
        raise

print("\npre-flight OK — both self-checks passed, safe to run the notebook for real")
