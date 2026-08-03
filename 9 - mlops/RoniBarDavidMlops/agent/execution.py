"""SQL execution helper (provided complete).

execute_sql() runs the agent's SQL against the target DB in read-only mode
and returns a structured ExecutionResult. The verify node consumes this
to decide whether the answer looks plausible.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass

from agent.schema import db_path


@dataclass
class ExecutionResult:
    ok: bool
    rows: list[tuple] | None = None
    columns: list[str] | None = None
    error: str | None = None
    row_count: int = 0

    def render(self, max_rows: int = 10) -> str:
        """Compact text rendering for prompt context."""
        if not self.ok:
            return f"ERROR: {self.error}"
        if self.row_count == 0:
            return "OK: 0 rows returned."
        cols = ", ".join(self.columns or [])
        preview = "\n".join(
            " | ".join(str(c) for c in row) for row in (self.rows or [])[:max_rows]
        )
        more = f"\n... ({self.row_count - max_rows} more rows)" if self.row_count > max_rows else ""
        return f"OK: {self.row_count} rows.\nCOLUMNS: {cols}\nFIRST ROWS:\n{preview}{more}"


def execute_sql(db_id: str, sql: str, timeout_seconds: float = 5.0) -> ExecutionResult:
    """Run SQL against db_id's sqlite, return result or error.

    Uses set_progress_handler to enforce a real query timeout — sqlite3's
    connect(timeout=) only controls lock acquisition, not query duration.
    """
    path = db_path(db_id)
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
            deadline = time.monotonic() + timeout_seconds

            def _check_timeout() -> int:
                return 1 if time.monotonic() > deadline else 0

            conn.set_progress_handler(_check_timeout, 100)
            cur = conn.execute(sql)
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall()
            return ExecutionResult(ok=True, rows=rows, columns=cols, row_count=len(rows))
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e).lower():
            return ExecutionResult(ok=False, error=f"QueryTimeout: SQL exceeded {timeout_seconds}s")
        return ExecutionResult(ok=False, error=f"{type(e).__name__}: {e}")
    except Exception as e:  # noqa: BLE001
        return ExecutionResult(ok=False, error=f"{type(e).__name__}: {e}")
