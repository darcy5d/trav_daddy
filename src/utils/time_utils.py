"""Canonical UTC timestamp helpers.

Use `utc_now_iso()` instead of copy-pasting local `_utc_now_iso()` / `_now_iso()`
helpers across modules.
"""

from __future__ import annotations

from datetime import datetime, timezone


def utc_now_iso() -> str:
    """Return the current timezone-aware UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()
