"""Canonical Polymarket P&L and taker-fee math.

Polymarket charges the taker fee on gross exit proceeds (payout on settlement
or proceeds on a SELL exit), not on entry stake — so a losing settlement
(gross_proceeds == 0) incurs zero fee.
"""

from __future__ import annotations

from typing import Optional

from src.integrations.odds.polymarket_compare import POLYMARKET_TAKER_FEE


def compute_taker_fee(
    proceeds_usdc: float,
    fee_pct: float = POLYMARKET_TAKER_FEE,
) -> float:
    """Polymarket taker fee charged on gross exit proceeds (0 on a loss)."""
    return proceeds_usdc * fee_pct


def compute_proceeds_pnl(
    cost_usdc: float,
    proceeds_usdc: float,
    fee_pct: float = POLYMARKET_TAKER_FEE,
) -> float:
    """Net signed USD P&L given entry cost and gross exit proceeds."""
    fee = compute_taker_fee(proceeds_usdc, fee_pct=fee_pct)
    return round(proceeds_usdc - cost_usdc - fee, 4)


def compute_exit_pnl(
    fill_price: Optional[float],
    fill_size_usdc: Optional[float],
    exit_price: Optional[float],
    fee_pct: float = POLYMARKET_TAKER_FEE,
) -> Optional[float]:
    """Net signed USD P&L for exiting a position at `exit_price`.

    Applies uniformly to binary settlement (`exit_price` in {0.0, 1.0}) and
    in-play cashout (`exit_price` = sell price). Returns None if any input is
    missing or `fill_price <= 0`.
    """
    if fill_price is None or fill_size_usdc is None or exit_price is None:
        return None
    if fill_price <= 0:
        return None
    shares = fill_size_usdc / fill_price
    gross_proceeds = shares * float(exit_price)
    return compute_proceeds_pnl(fill_size_usdc, gross_proceeds, fee_pct=fee_pct)
