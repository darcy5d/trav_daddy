"""Tests and repo-wide AST guardrails for src.data.database connection lifecycle.

Enforces the invariant introduced in commits b27353f and 2566955 (and regressed
in 40c5124 at scripts/poly_competition_coverage.py:178): callers must never use
`with get_connection()` or `with sqlite3.connect()` for connection lifecycle,
because sqlite3.Connection.__exit__ only commits/rolls back and never closes.
"""

from __future__ import annotations

import ast
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from src.data.database import get_connection, get_db_connection


REPO_ROOT = Path(__file__).resolve().parent.parent
SCAN_DIRS = ("app", "src", "scripts", "tests")


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name):
                return f"{node.func.value.id}.{node.func.attr}"
            return node.func.attr
    return None


def _iter_python_files(*dirs: str) -> list[Path]:
    files: list[Path] = []
    for d in dirs:
        root = REPO_ROOT / d
        if root.exists():
            files.extend(sorted(root.rglob("*.py")))
    return files


def test_get_db_connection_closes_on_success(tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    with get_db_connection(db) as conn:
        conn.execute("CREATE TABLE t (x INTEGER)")
        conn.execute("INSERT INTO t VALUES (1)")

    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def test_get_db_connection_closes_on_error(tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    with pytest.raises(RuntimeError):
        with get_db_connection(db) as conn:
            conn.execute("CREATE TABLE t (x INTEGER)")
            raise RuntimeError("boom")

    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def test_sqlite_connection_context_manager_does_not_close(tmp_path: Path) -> None:
    """sqlite3.Connection.__exit__ commits/rolls back only; it leaves the FD open."""
    db = tmp_path / "test.db"
    conn = get_connection(db)
    with conn:
        conn.execute("CREATE TABLE t (x INTEGER)")

    conn.execute("SELECT 1")
    conn.close()


def test_no_with_raw_sqlite_connection_anywhere() -> None:
    """Forbid `with get_connection(...)` and `with sqlite3.connect(...)` repo-wide."""
    offenders: list[str] = []
    for path in _iter_python_files(*SCAN_DIRS):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.With, ast.AsyncWith)):
                continue
            for item in node.items:
                callee = _call_name(item.context_expr)
                if callee in {"get_connection", "sqlite3.connect"}:
                    rel = path.relative_to(REPO_ROOT)
                    offenders.append(f"{rel}:{node.lineno} uses `with {callee}(...)`")

    assert not offenders, (
        "sqlite3.Connection.__exit__ commits/rolls back without closing the file "
        "descriptor. Replace `with get_connection(...)` / `with sqlite3.connect(...)` "
        "with `with get_db_connection(...) as conn:`:\n  "
        + "\n  ".join(offenders)
    )


def test_app_and_src_never_call_raw_get_connection() -> None:
    """app/ and src/ (except src/data/database.py) must use get_db_connection()."""
    allowed = {Path("src/data/database.py")}
    offenders: list[str] = []
    for path in _iter_python_files("app", "src"):
        rel = path.relative_to(REPO_ROOT)
        if rel in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            callee = _call_name(node)
            if callee in {"get_connection", "sqlite3.connect"}:
                offenders.append(f"{rel}:{node.lineno} calls {callee}()")

    assert not offenders, (
        "app/ and src/ must use `with get_db_connection() as conn:` so connections are "
        "always closed even when a query or route raises:\n  "
        + "\n  ".join(offenders)
    )


def test_scripts_never_call_raw_get_connection() -> None:
    """scripts/ must use get_db_connection(), not raw get_connection() with manual close()."""
    offenders: list[str] = []
    for path in _iter_python_files("scripts"):
        rel = path.relative_to(REPO_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if _call_name(node) == "get_connection":
                offenders.append(f"{rel}:{node.lineno} calls get_connection()")

    assert not offenders, (
        "scripts/ must use `with get_db_connection() as conn:` instead of raw "
        "`get_connection()`:\n  " + "\n  ".join(offenders)
    )


def test_scan_for_cashouts_closes_owned_connection_on_error(tmp_path: Path) -> None:
    from src.integrations.polymarket import cashout

    conn = get_connection(tmp_path / "empty.db")
    with patch("src.data.database.get_connection", return_value=conn):
        with pytest.raises(sqlite3.OperationalError):
            cashout.scan_for_cashouts(conn=None, poly_client=object())

    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def test_reconcile_pending_bets_closes_owned_connection_on_error(tmp_path: Path) -> None:
    from src.integrations.polymarket import reconcile

    conn = get_connection(tmp_path / "empty.db")
    with (
        patch("src.data.database.get_connection", return_value=conn),
        patch.object(reconcile, "_fetch_unsettled_bets", side_effect=RuntimeError("boom")),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            reconcile.reconcile_pending_bets(conn=None, poly_client=object())

    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")
