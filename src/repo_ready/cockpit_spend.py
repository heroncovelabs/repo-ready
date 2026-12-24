"""Exact-Decimal spend burn-rate tracker."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

_CENT = Decimal("0.01")


def _parse_usd(name: str, value: object) -> Decimal:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a decimal string")
    text = value.strip()
    if not text:
        raise ValueError(f"{name} must not be empty")
    try:
        number = Decimal(text)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


def compute_burn_rate(cap_usd: str, spent_usd: str, elapsed_minutes: float) -> dict:
    """Return spend, remaining budget, utilization and hourly burn rate.

    Raises ValueError for invalid or negative inputs. A zero cap is rejected
    because utilization would be undefined.
    """
    cap = _parse_usd("cap_usd", cap_usd)
    spent = _parse_usd("spent_usd", spent_usd)
    if isinstance(elapsed_minutes, bool) or not isinstance(elapsed_minutes, (int, float)):
        raise ValueError("elapsed_minutes must be a number")
    try:
        minutes = Decimal(str(elapsed_minutes))
    except InvalidOperation:
        raise ValueError("elapsed_minutes is not a valid number") from None
    if not minutes.is_finite():
        raise ValueError("elapsed_minutes must be finite")
    if minutes < 0:
        raise ValueError("elapsed_minutes must not be negative")
    if cap == 0:
        raise ValueError("cap_usd must be greater than zero")

    remaining = cap - spent
    utilization = (spent * 100 / cap).quantize(_CENT, rounding=ROUND_HALF_UP)
    if minutes == 0:
        per_hour = "0.00"
    else:
        per_hour = str((spent * 60 / minutes).quantize(_CENT, rounding=ROUND_HALF_UP))
    return {
        "cap_usd": str(cap),
        "spent_usd": str(spent),
        "remaining_usd": str(remaining),
        "utilization_pct": str(utilization),
        "usd_per_hour": per_hour,
        "over_cap": spent > cap,
    }
