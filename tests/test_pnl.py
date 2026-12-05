"""Unit tests and repo-wide AST guardrails for Polymarket P&L and fee math.

Prevents recurrence of commit a1cf9b2 (charging taker fee on stake instead of
gross proceeds) and stale re-definitions of POLYMARKET_TAKER_FEE.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.integrations.odds.polymarket_compare import POLYMARKET_TAKER_FEE
from src.integrations.polymarket.pnl import compute_exit_pnl, compute_proceeds_pnl


REPO_ROOT = Path(__file__).resolve().parent.parent
CANONICAL_FEE_FILE = Path("src/integrations/odds/polymarket_compare.py")
SCAN_DIRS = ("app", "src", "scripts")

_STAKE_NAMES = {"stake", "bet_size", "fill_size_usdc", "cost_usdc", "entry_cost_sold"}
_FEE_RATE_NAMES = {"fee_pct", "POLYMARKET_TAKER_FEE"}


def _iter_python_files() -> list[Path]:
    files: list[Path] = []
    for d in SCAN_DIRS:
        root = REPO_ROOT / d
        if root.exists():
            files.extend(sorted(root.rglob("*.py")))
    return files


def _names_in_mult(node: ast.AST) -> set[str]:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Mult):
        return set()
    names: set[str] = set()
    for side in (node.left, node.right):
        if isinstance(side, ast.Name):
            names.add(side.id)
        elif isinstance(side, ast.Attribute):
            names.add(side.attr)
    return names


def test_loss_incurs_zero_fee() -> None:
    """A settled loss (exit_price=0) loses exactly the stake — zero fee."""
    assert compute_exit_pnl(0.40, 100.0, 0.0, fee_pct=0.03) == -100.0


def test_win_charges_fee_on_gross_payout_not_stake() -> None:
    """At $0.40, $100 buys 250 shares; win pays $250 gross, fee is $7.50, net $142.50."""
    assert compute_exit_pnl(0.40, 100.0, 1.0, fee_pct=0.03) == pytest.approx(142.5)


def test_cashout_charges_fee_on_gross_proceeds() -> None:
    """Selling at $0.60 yields $150 gross, $4.50 fee (3%), net +$45.50."""
    assert compute_exit_pnl(0.40, 100.0, 0.60, fee_pct=0.03) == pytest.approx(45.5)


def test_proceeds_pnl_matches_exit_pnl() -> None:
    assert compute_proceeds_pnl(100.0, 150.0, fee_pct=0.03) == pytest.approx(45.5)
    assert compute_proceeds_pnl(100.0, 0.0, fee_pct=0.03) == -100.0


def test_invalid_inputs_return_none() -> None:
    assert compute_exit_pnl(None, 100.0, 1.0) is None
    assert compute_exit_pnl(0.5, None, 1.0) is None
    assert compute_exit_pnl(0.5, 100.0, None) is None
    assert compute_exit_pnl(0.0, 100.0, 1.0) is None
    assert compute_exit_pnl(-0.1, 100.0, 1.0) is None


def test_default_fee_uses_canonical_constant() -> None:
    expected = round((100.0 / 0.5) * 1.0 - 100.0 - (100.0 / 0.5) * POLYMARKET_TAKER_FEE, 4)
    assert compute_exit_pnl(0.5, 100.0, 1.0) == pytest.approx(expected)


def test_single_source_of_truth_for_polymarket_taker_fee() -> None:
    """Forbid re-defining POLYMARKET_TAKER_FEE outside polymarket_compare.py."""
    offenders: list[str] = []
    for path in _iter_python_files():
        rel = path.relative_to(REPO_ROOT)
        if rel == CANONICAL_FEE_FILE:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            targets: list[ast.AST] = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id == "POLYMARKET_TAKER_FEE":
                    offenders.append(f"{rel}:{node.lineno} redefines POLYMARKET_TAKER_FEE")

    assert not offenders, (
        "Import POLYMARKET_TAKER_FEE from src.integrations.odds.polymarket_compare "
        "instead of hardcoding a local copy:\n  " + "\n  ".join(offenders)
    )


def test_no_fee_charged_on_stake_in_pnl_code() -> None:
    """Forbid `fee = <stake> * <fee_rate>` (the exact a1cf9b2 bug) repo-wide."""
    offenders: list[str] = []
    for path in _iter_python_files():
        rel = path.relative_to(REPO_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                target_names = {t.id for t in node.targets if isinstance(t, ast.Name)}
                if "fee" in target_names:
                    mult_names = _names_in_mult(node.value)
                    if (mult_names & _STAKE_NAMES) and (mult_names & _FEE_RATE_NAMES):
                        offenders.append(
                            f"{rel}:{node.lineno} computes `fee` on stake instead of gross proceeds"
                        )

    assert not offenders, (
        "Polymarket taker fee applies to gross exit proceeds (0 on a loss), not entry stake. "
        "Delegate to `src.integrations.polymarket.pnl.compute_exit_pnl` or "
        "`compute_proceeds_pnl` instead:\n  " + "\n  ".join(offenders)
    )
