"""Read-only, bounded SQL access for Ollama tool calls."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path

from cricket_assistant.data_store import API_TABLES, DB_FILE, TABLES

MAX_SQL_LENGTH = 4_000
MAX_RESULT_ROWS = 100
MAX_RESULT_CHARACTERS = 24_000
QUERY_TIMEOUT_SECONDS = 5


def _allowed_tables() -> set[str]:
    return (set(TABLES) - {"chat_history"}) | (set(API_TABLES) - {"api_source_metadata"})


def get_database_schema() -> str:
    """Return existing cricket table names and columns for SQL planning."""
    allowed = _allowed_tables()
    uri = f"{Path(DB_FILE).resolve().as_uri()}?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True, timeout=2)
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        sections = []
        for (table,) in tables:
            if table not in allowed:
                continue
            columns = [f"{row[1]} {row[2] or 'TEXT'}" for row in connection.execute(f'PRAGMA table_info("{table}")')]
            sections.append(f"{table}({', '.join(columns)})")
        connection.close()
    except sqlite3.Error as error:
        raise RuntimeError(f"Cannot inspect the local cricket database: {error}") from error
    return "\n".join(sections) or "No cricket tables are available yet."


def execute_readonly_query(sql: str) -> str:
    """Run one SELECT/CTE against approved IPL tables, rejecting all writes."""
    sql = str(sql).strip()
    if not sql or len(sql) > MAX_SQL_LENGTH:
        return json.dumps({"error": f"SQL must contain 1 to {MAX_SQL_LENGTH} characters."})
    if sql.endswith(";"):
        sql = sql[:-1].rstrip()
    if ";" in sql or not re.match(r"^(select|with)\b", sql, re.I):
        return json.dumps({"error": "Only one SELECT statement or read-only CTE is allowed."})

    allowed = _allowed_tables()
    uri = f"{Path(DB_FILE).resolve().as_uri()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=QUERY_TIMEOUT_SECONDS)
    deadline = time.monotonic() + QUERY_TIMEOUT_SECONDS

    def authorize(action: int, arg1: str | None, _arg2: str | None, _database: str | None, _trigger: str | None) -> int:
        if action == sqlite3.SQLITE_FUNCTION:
            return sqlite3.SQLITE_DENY if str(_arg2 or arg1 or "").casefold() == "load_extension" else sqlite3.SQLITE_OK
        if action in {sqlite3.SQLITE_SELECT, getattr(sqlite3, "SQLITE_RECURSIVE", -1)}:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and arg1 in allowed:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    connection.set_authorizer(authorize)
    connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 2_000)
    try:
        cursor = connection.execute(sql)
        columns = [description[0] for description in cursor.description or []]
        rows = cursor.fetchmany(MAX_RESULT_ROWS + 1)
        truncated = len(rows) > MAX_RESULT_ROWS
        rows = rows[:MAX_RESULT_ROWS]
        result = [
            {column: (value[:500] if isinstance(value, str) else value) for column, value in zip(columns, row)}
            for row in rows
        ]
        payload = {"columns": columns, "rows": result, "truncated": truncated}
        serialized = json.dumps(payload, default=str)
        while len(serialized) > MAX_RESULT_CHARACTERS and result:
            result.pop()
            payload["truncated"] = True
            serialized = json.dumps(payload, default=str)
        return serialized
    except sqlite3.Error as error:
        return json.dumps({"error": f"The read-only IPL query was rejected or failed: {error}"})
    finally:
        connection.close()
