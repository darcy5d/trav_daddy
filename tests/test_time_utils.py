"""Unit tests and duplication guardrails for canonical UTC timestamp helpers."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
from pathlib import Path

from src.utils.time_utils import utc_now_iso


REPO_ROOT = Path(__file__).resolve().parent.parent
CANONICAL_REL = Path("src/utils/time_utils.py")
SCAN_DIRS = ("app", "src", "scripts")
FORBIDDEN_HELPER_NAMES = frozenset({"_utc_now_iso", "utc_now_iso", "_now_iso"})


def _is_utc_now_iso_one_liner(node: ast.FunctionDef) -> bool:
    """Detect zero-arg helpers whose body is solely `return datetime.now(timezone.utc).isoformat()`."""
    if node.args.args or node.args.kwonlyargs or node.args.vararg or node.args.kwarg:
        return False
    stmts = [
        s for s in node.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
    ]
    if len(stmts) != 1 or not isinstance(stmts[0], ast.Return):
        return False
    ret = stmts[0].value
    if (
        isinstance(ret, ast.Call)
        and isinstance(ret.func, ast.Attribute)
        and ret.func.attr == "isoformat"
        and isinstance(ret.func.value, ast.Call)
        and isinstance(ret.func.value.func, ast.Attribute)
        and ret.func.value.func.attr == "now"
    ):
        return True
    return False


def test_utc_now_iso_returns_timezone_aware_utc_iso_string() -> None:
    ts = utc_now_iso()
    parsed = datetime.fromisoformat(ts)
    assert parsed.tzinfo is not None
    assert parsed.utcoffset() == timezone.utc.utcoffset(parsed)


def test_no_duplicate_utc_now_iso_helpers() -> None:
    """Forbid local redefinitions of _utc_now_iso() / _now_iso() outside src/utils/time_utils.py."""
    offenders: list[str] = []
    for d in SCAN_DIRS:
        root = REPO_ROOT / d
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(REPO_ROOT)
            if rel == CANONICAL_REL:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef):
                    continue
                if node.name in FORBIDDEN_HELPER_NAMES or _is_utc_now_iso_one_liner(node):
                    offenders.append(f"{rel}:{node.lineno} defines {node.name}()")

    assert not offenders, (
        "Import `utc_now_iso` from `src.utils.time_utils` instead of redefining "
        "local UTC ISO timestamp helpers:\n  " + "\n  ".join(offenders)
    )
