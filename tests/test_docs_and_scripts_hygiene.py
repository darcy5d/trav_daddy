"""Guardrails against README drift and hardcoded virtualenv paths in shell scripts."""

from __future__ import annotations

import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
README_PATH = REPO_ROOT / "README.md"
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _parse_markdown_headings(text: str) -> list[tuple[int, int, str]]:
    """Return (lineno, level, heading_text) for headings outside fenced code blocks."""
    headings: list[tuple[int, int, str]] = []
    in_fence = False
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if m:
            headings.append((lineno, len(m.group(1)), m.group(2)))
    return headings


def test_readme_has_no_duplicate_or_empty_headings() -> None:
    text = README_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()
    headings = _parse_markdown_headings(text)

    seen: dict[str, int] = {}
    duplicates: list[str] = []
    for lineno, _level, title in headings:
        if title in seen:
            duplicates.append(
                f"README.md:{lineno} duplicates heading {title!r} (first at line {seen[title]})"
            )
        else:
            seen[title] = lineno

    empty: list[str] = []
    for idx, (lineno, level, title) in enumerate(headings[:-1]):
        next_lineno, next_level, _ = headings[idx + 1]
        if next_level <= level:
            body_lines = [l for l in lines[lineno : next_lineno - 1] if l.strip()]
            if not body_lines:
                empty.append(f"README.md:{lineno} heading {title!r} has an empty body")

    assert not duplicates and not empty, (
        "README.md heading hygiene errors:\n  " + "\n  ".join(duplicates + empty)
    )


def test_readme_does_not_claim_live_betting_route_is_unshipped() -> None:
    app_main = (REPO_ROOT / "app/main.py").read_text(encoding="utf-8")
    assert "@app.route('/live-betting')" in app_main
    readme = README_PATH.read_text(encoding="utf-8")
    assert "will appear once Phase 6 ships" not in readme, (
        "README.md still claims /live-betting is unshipped even though "
        "@app.route('/live-betting') is live in app/main.py"
    )


def test_shell_scripts_do_not_hardcode_venv_python() -> None:
    """Shell scripts should resolve ${VENV} / venv311 / venv / python3 rather than hardcoding venv/bin/python."""
    offenders: list[str] = []
    for path in sorted(SCRIPTS_DIR.glob("*.sh")):
        rel = path.relative_to(REPO_ROOT)
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if re.search(r"(?<![\"$/\w])venv/bin/python\b", code):
                # Allow fallback checks like `elif [ -x venv/bin/python ]; then`
                if re.search(r"\[\s*-[efx]\s+.*venv/bin/python", code):
                    continue
                if re.search(r"PYTHON=.*venv/bin/python", code):
                    continue
                offenders.append(f"{rel}:{lineno} invokes hardcoded `venv/bin/python`")

    assert not offenders, (
        "Do not hardcode `venv/bin/python` in scripts/*.sh (Apple Silicon uses venv311). "
        "Resolve via `${VENV:-...}` with fallback to venv311/venv/python3:\n  "
        + "\n  ".join(offenders)
    )
