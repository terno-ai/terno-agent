"""SQL query tool for direct database interaction.

Runs read-only SQL queries against the configured database and returns
results in a tabular format. Write operations (INSERT, UPDATE, DELETE,
DROP, etc.) are blocked by default for safety.
"""

from __future__ import annotations

import re
import time
from typing import Any

from terno_agent.core.exceptions import ToolError
from terno_agent.core.tool import ToolSchema

_MAX_ROWS = 500
_MAX_OUTPUT = 64_000

_WRITE_PATTERN = re.compile(
    r"^\s*(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|MERGE|GRANT|REVOKE)\b",
    re.IGNORECASE | re.MULTILINE,
)


class SqlQueryTool:
    """Execute SQL queries against the configured database."""

    parallel_safe = True

    def __init__(
        self,
        database_url: str,
        *,
        allow_writes: bool = False,
        max_rows: int = _MAX_ROWS,
        max_output_chars: int = _MAX_OUTPUT,
    ) -> None:
        self.database_url = database_url
        self.allow_writes = allow_writes
        self.max_rows = max_rows
        self.max_output_chars = max_output_chars
        self._engine = None

    def _get_engine(self):
        if self._engine is None:
            from sqlalchemy import create_engine
            self._engine = create_engine(self.database_url)
        return self._engine

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name="sql_query",
            description=(
                "Execute a SQL query against the database and return results "
                "as a formatted table. Use this for SELECT queries to explore "
                "data, check schema (SHOW TABLES, information_schema), and "
                "answer data questions directly. "
                + ("Write operations (INSERT/UPDATE/DELETE) are allowed."
                   if self.allow_writes
                   else "Read-only — write operations are blocked for safety.")
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "SQL query to execute.",
                    },
                    "max_rows": {
                        "type": "integer",
                        "description": f"Maximum rows to return (default {self.max_rows}).",
                    },
                },
                "required": ["query"],
            },
        )

    def run(self, **kwargs: Any) -> str:
        query = (kwargs.get("query") or "").strip()
        if not query:
            raise ToolError("sql_query requires a 'query' argument.")

        max_rows = int(kwargs.get("max_rows") or self.max_rows)
        if max_rows <= 0:
            raise ToolError("max_rows must be positive.")

        if not self.allow_writes and _WRITE_PATTERN.search(query):
            raise ToolError(
                "Write operations are not allowed. This tool is read-only. "
                "Use run_python with SQLAlchemy if you need to modify data."
            )

        try:
            return self._execute(query, max_rows)
        except ToolError:
            raise
        except Exception as e:
            error_type = type(e).__name__
            return f"SQL Error ({error_type}): {e}"

    def _execute(self, query: str, max_rows: int) -> str:
        from sqlalchemy import text

        engine = self._get_engine()
        start = time.monotonic()

        with engine.connect() as conn:
            result = conn.execute(text(query))
            elapsed = time.monotonic() - start

            if result.returns_rows:
                columns = list(result.keys())
                rows = result.fetchmany(max_rows + 1)
                truncated = len(rows) > max_rows
                if truncated:
                    rows = rows[:max_rows]
                return _format_table(
                    columns, rows, elapsed, truncated, max_rows, self.max_output_chars,
                )
            else:
                rowcount = result.rowcount
                conn.commit()
                return f"Query executed successfully. Rows affected: {rowcount}. Time: {elapsed:.3f}s"

    def close(self) -> None:
        """Dispose of the database engine."""
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None


def _format_table(
    columns: list[str],
    rows: list,
    elapsed: float,
    truncated: bool,
    max_rows: int,
    max_chars: int,
) -> str:
    if not rows:
        return f"Query returned 0 rows. Time: {elapsed:.3f}s"

    str_rows = [[str(v) if v is not None else "NULL" for v in row] for row in rows]
    widths = [len(c) for c in columns]
    for row in str_rows:
        for i, val in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], min(len(val), 50))

    def _fmt_row(values: list[str]) -> str:
        cells = []
        for i, v in enumerate(values):
            w = widths[i] if i < len(widths) else len(v)
            display = v[:50] + "…" if len(v) > 50 else v
            cells.append(display.ljust(w))
        return " | ".join(cells)

    header = _fmt_row(columns)
    separator = "-+-".join("-" * w for w in widths)
    lines = [header, separator]
    for row in str_rows:
        lines.append(_fmt_row(row))

    footer = f"\n{len(rows)} row{'s' if len(rows) != 1 else ''}"
    if truncated:
        footer += f" (truncated at {max_rows})"
    footer += f". Time: {elapsed:.3f}s"
    lines.append(footer)

    output = "\n".join(lines)
    if len(output) > max_chars:
        output = output[:max_chars] + f"\n... [truncated {len(output) - max_chars} chars]"
    return output


__all__ = ["SqlQueryTool"]
