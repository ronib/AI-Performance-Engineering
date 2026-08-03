"""Eval runner using execution accuracy.

Reads evals/eval_set.jsonl, calls the agent at AGENT_URL on each question,
then compares the agent's SQL output to the gold SQL by *executed rows*
(canonicalized: sorted, stringified, None-coerced to empty).

Helpers (run_sql / canonicalize / matches) are provided. You implement
eval_one() and summarize().

Run:
    uv run python evals/run_eval.py --out results/eval_baseline.json
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_FILE = ROOT / "evals" / "eval_set.jsonl"
DEFAULT_OUT_FILE = ROOT / "results" / "eval_baseline.json"
DB_DIR = ROOT / "data" / "bird"
AGENT_URL_DEFAULT = "http://localhost:8001/answer"


# ---------- Helpers (provided) -----------------------------------------

def run_sql(db_id: str, sql: str, timeout: float = 5.0) -> tuple[bool, list[tuple] | None, str | None]:
    """Run sql against db_id in read-only mode. Returns (ok, rows, error)."""
    path = DB_DIR / f"{db_id}.sqlite"
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=timeout) as conn:
            cur = conn.execute(sql)
            rows = cur.fetchall()
            return True, rows, None
    except Exception as e:  # noqa: BLE001
        return False, None, f"{type(e).__name__}: {e}"


def canonicalize(rows: list[tuple] | None) -> list[tuple] | None:
    """Sort rows; coerce cells to str; None -> ''."""
    if rows is None:
        return None
    return sorted(tuple("" if c is None else str(c) for c in row) for row in rows)


def matches(gold_rows: list[tuple] | None, pred_rows: list[tuple] | None) -> bool:
    if gold_rows is None or pred_rows is None:
        return False
    return canonicalize(gold_rows) == canonicalize(pred_rows)


# ---------- Implement these (Phase 5) ----------------------------------

def eval_one(question: dict, agent_url: str) -> dict:
    """Score one question. Return a dict capturing per-iteration correctness."""
    q = question["question"]
    db_id = question["db_id"]
    gold_sql = question["gold_sql"]

    # Run gold SQL to get the reference rows
    gold_ok, gold_rows, gold_err = run_sql(db_id, gold_sql)
    if not gold_ok:
        return {
            "question": q,
            "db_id": db_id,
            "gold_sql": gold_sql,
            "gold_error": gold_err,
            "agent_error": None,
            "iter_correct": [],
            "final_correct": False,
            "skipped": True,
        }

    # Call the agent
    try:
        resp = httpx.post(agent_url, json={"question": q, "db": db_id, "tags": {"phase": "5", "config": "baseline"}}, timeout=120.0)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        return {
            "question": q,
            "db_id": db_id,
            "gold_sql": gold_sql,
            "gold_error": None,
            "agent_error": str(e),
            "iter_correct": [],
            "final_correct": False,
            "skipped": False,
        }

    history = data.get("history", [])
    agent_error = data.get("error")

    # Score each iteration in history
    iter_correct: list[bool] = []
    for entry in history:
        sql = entry.get("sql", "")
        ok, rows, _ = run_sql(db_id, sql)
        iter_correct.append(matches(gold_rows, rows) if ok else False)

    final_correct = iter_correct[-1] if iter_correct else False

    return {
        "question": q,
        "db_id": db_id,
        "gold_sql": gold_sql,
        "agent_sql": data.get("sql", ""),
        "gold_error": None,
        "agent_error": agent_error,
        "iterations": data.get("iterations", 0),
        "iter_correct": iter_correct,
        "final_correct": final_correct,
        "skipped": False,
    }


def summarize(results: list[dict]) -> dict:
    """Aggregate per-question results with per-iteration pass rates.

    Per-iteration carry-forward: if the agent stopped at iteration j < k,
    treat iteration k as having the same result as iteration j.
    """
    scored = [r for r in results if not r.get("skipped")]
    n = len(scored)
    if n == 0:
        return {"n": 0, "overall_pass_rate": 0.0, "per_iteration_pass_rate": {}}

    # Find max iterations across all questions
    max_iters = max((len(r["iter_correct"]) for r in scored), default=1)

    # Per-iteration pass rate with carry-forward
    iter_pass: dict[int, int] = {}
    for k in range(1, max_iters + 1):
        correct = 0
        for r in scored:
            ic = r["iter_correct"]
            if not ic:
                continue
            # Carry-forward: use last available result if k exceeds history
            result_at_k = ic[k - 1] if k <= len(ic) else ic[-1]
            if result_at_k:
                correct += 1
        iter_pass[k] = correct

    overall_pass_rate = sum(r["final_correct"] for r in scored) / n
    per_iter = {f"iter_{k}": round(v / n, 3) for k, v in iter_pass.items()}

    loop_value = None
    if max_iters > 1:
        iter1_rate = per_iter.get("iter_1", 0)
        final_rate = per_iter.get(f"iter_{max_iters}", overall_pass_rate)
        improvement = round(final_rate - iter1_rate, 3)
        loop_value = f"iter_1={iter1_rate} → iter_{max_iters}={final_rate} (improvement={improvement:+.3f})"

    return {
        "n": n,
        "skipped": len(results) - n,
        "overall_pass_rate": round(overall_pass_rate, 3),
        "per_iteration_pass_rate": per_iter,
        "loop_value": loop_value,
    }


# ---------- Main (provided) --------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_FILE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_FILE)
    parser.add_argument("--agent-url", default=AGENT_URL_DEFAULT)
    args = parser.parse_args()

    questions = [json.loads(line) for line in args.eval_set.read_text().splitlines() if line.strip()]
    print(f"Loaded {len(questions)} eval questions from {args.eval_set}")

    results: list[dict] = []
    t0 = time.monotonic()
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q['db_id']}: {q['question'][:60]}...", flush=True)
        results.append(eval_one(q, args.agent_url))
    elapsed = time.monotonic() - t0

    summary = summarize(results)
    out = {
        "summary": summary,
        "wall_clock_seconds": elapsed,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"Wrote {args.out}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
