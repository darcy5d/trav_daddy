"""Static correctness and timezone-aware UTC guardrails.

Backs up pyproject.toml's [tool.ruff.lint] rules inside pytest so the checks
still run in environments where ruff is not installed, catching:
  - naive datetime.utcnow() / datetime.utcfromtimestamp() (commits 066ebd1, 14a73bc)
  - bare `except:` clauses swallowing SystemExit / KeyboardInterrupt
  - duplicate literal keys in dict literals
  - regression on PolymarketComparisonService._model_outcome_prob_for_label
    for MARKET_TYPE_TOSS_MATCH_DOUBLE (undefined `norm_t1` NameError)
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.integrations.odds.polymarket_compare import (
    MARKET_TYPE_TOSS_MATCH_DOUBLE,
    PolymarketComparisonService,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
SCAN_DIRS = ("app", "src", "scripts", "tests")


def _iter_python_files() -> list[Path]:
    files: list[Path] = []
    for d in SCAN_DIRS:
        root = REPO_ROOT / d
        if root.exists():
            files.extend(sorted(root.rglob("*.py")))
    return files


def test_no_naive_utcnow_or_utcfromtimestamp() -> None:
    """Use datetime.now(timezone.utc) / datetime.fromtimestamp(ts, tz=timezone.utc)."""
    offenders: list[str] = []
    for path in _iter_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in {"utcnow", "utcfromtimestamp"}:
                    rel = path.relative_to(REPO_ROOT)
                    offenders.append(f"{rel}:{node.lineno} calls .{node.func.attr}()")

    assert not offenders, (
        "Naive UTC timestamps break timezone parsing (commits 066ebd1, 14a73bc) and "
        "are deprecated in Python 3.12+. Replace with `datetime.now(timezone.utc)` or "
        "`datetime.fromtimestamp(ts, tz=timezone.utc)`:\n  " + "\n  ".join(offenders)
    )


def test_no_bare_except() -> None:
    """Catch Exception (or narrower), never bare `except:`."""
    offenders: list[str] = []
    for path in _iter_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                rel = path.relative_to(REPO_ROOT)
                offenders.append(f"{rel}:{node.lineno} uses bare `except:`")

    assert not offenders, (
        "Bare `except:` swallows KeyboardInterrupt and SystemExit. "
        "Use `except Exception:` (or a narrower exception type):\n  "
        + "\n  ".join(offenders)
    )


def test_no_duplicate_dict_literal_keys() -> None:
    """Duplicate literal keys silently overwrite earlier entries."""
    offenders: list[str] = []
    for path in _iter_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            seen: dict[object, int] = {}
            for key in node.keys:
                if isinstance(key, ast.Constant):
                    k = (type(key.value), key.value)
                    if k in seen:
                        rel = path.relative_to(REPO_ROOT)
                        offenders.append(
                            f"{rel}:{key.lineno} duplicates dict key {key.value!r} "
                            f"(first seen at line {seen[k]})"
                        )
                    else:
                        seen[k] = key.lineno

    assert not offenders, (
        "Duplicate literal dictionary keys silently drop earlier mappings:\n  "
        + "\n  ".join(offenders)
    )


def test_no_sys_path_mutations() -> None:
    """Repo is installable via `pip install -e .`; do not mutate sys.path in modules."""
    offenders: list[str] = []
    for path in _iter_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"insert", "append"}
                and isinstance(node.func.value, ast.Attribute)
                and isinstance(node.func.value.value, ast.Name)
                and node.func.value.value.id == "sys"
                and node.func.value.attr == "path"
            ):
                rel = path.relative_to(REPO_ROOT)
                offenders.append(f"{rel}:{node.lineno} calls sys.path.{node.func.attr}()")

    assert not offenders, (
        "Do not hack sys.path in modules — install the repo editable via "
        "`pip install --no-deps -e .` (configured in pyproject.toml):\n  "
        + "\n  ".join(offenders)
    )


def test_toss_match_double_outcome_prob_does_not_raise_name_error() -> None:
    """Regression guard for undefined `norm_t1` in _model_outcome_prob_for_label."""
    market_probs = {
        "toss_match_double": {
            "toss_team1_match_team1": 0.30,
            "toss_team2_match_team1": 0.25,
            "toss_team1_match_team2": 0.20,
            "toss_team2_match_team2": 0.25,
        }
    }
    prob = PolymarketComparisonService._model_outcome_prob_for_label(
        MARKET_TYPE_TOSS_MATCH_DOUBLE,
        "Royal Challengers Bengaluru Win Toss & Win Match",
        "Royal Challengers Bangalore",
        "Mumbai Indians",
        market_probs,
    )
    assert prob == pytest.approx(30.0)
