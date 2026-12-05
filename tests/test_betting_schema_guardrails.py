"""Guardrails keeping betting test schemas in sync with production DDL.

Prevents the class of bugs seen in commits 68319de (invalid bet_ledger.status
'twap_active' slipped past hand-rolled test schemas lacking CHECK constraints)
and b9ddb22 (exit_cost_usdc added in database.py, missed in test_order_audit.py).
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pytest

from src.data.database import apply_betting_schema


REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = REPO_ROOT / "tests"

_MANAGED_BETTING_TABLES = (
    "bet_ledger",
    "order_plans",
    "order_chunks",
    "order_history",
    "live_model_snapshots",
    "mm_market_snapshots",
    "capital_flows",
)
_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?['\"`]?"
    r"(" + "|".join(_MANAGED_BETTING_TABLES) + r")\b",
    re.IGNORECASE,
)


def test_no_hand_rolled_betting_ddl_in_tests() -> None:
    """Every test touching betting tables must call apply_betting_schema(conn)."""
    offenders: list[str] = []
    for path in sorted(TESTS_DIR.glob("*.py")):
        if path.name == Path(__file__).name:
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            match = _CREATE_TABLE_RE.search(line)
            if match:
                rel = path.relative_to(REPO_ROOT)
                offenders.append(f"{rel}:{lineno} defines CREATE TABLE {match.group(1)}")

    assert not offenders, (
        "Hand-rolled betting DDL in tests drifts from production migrations and "
        "drops CHECK constraints. Replace CREATE TABLE with "
        "`from src.data.database import apply_betting_schema; apply_betting_schema(conn)`:\n  "
        + "\n  ".join(offenders)
    )


def test_bet_ledger_status_check_constraint_enforced() -> None:
    """Regression guard for 68319de: invalid status values must be rejected."""
    conn = sqlite3.connect(":memory:")
    apply_betting_schema(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO bet_ledger (
                proposed_at, fixture_key, market_type, model_prob,
                market_price_at_proposal, edge_pp, side, size_usdc, status, mode
            ) VALUES (
                '2026-06-01T00:00:00+00:00', 'fx-1', 'moneyline', 0.6,
                0.5, 10.0, 'BUY', 10.0, 'twap_active', 'auto'
            )
            """
        )
    conn.close()


def test_bet_ledger_includes_all_migration_columns() -> None:
    """Regression guard for b9ddb22: migrated columns exist on fresh schema."""
    conn = sqlite3.connect(":memory:")
    apply_betting_schema(conn)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(bet_ledger)").fetchall()}
    conn.close()

    required = {
        "bet_kind",
        "strategy_label",
        "exit_cost_usdc",
        "cashout_triggered_at",
        "cashout_reason",
        "match_settle_outcome",
        "kelly_uncapped_stake",
        "cancel_reason",
        "error_category",
        "reconciled_at",
    }
    missing = required - cols
    assert not missing, f"apply_betting_schema missing bet_ledger columns: {sorted(missing)}"
