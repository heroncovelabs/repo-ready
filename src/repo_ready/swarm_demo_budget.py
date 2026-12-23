"""Exact-Decimal budget summaries for swarm demos."""

from __future__ import annotations

import re
from decimal import Context, Decimal, Inexact

_DECIMAL_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def _parse(value: object, name: str) -> Decimal:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a decimal string")
    if _DECIMAL_RE.fullmatch(value) is None:
        raise ValueError(f"{name} is not a valid non-negative decimal: {value!r}")
    return Decimal(value)


def summarize_budget(cap_usd: str, settled_items: list[str]) -> dict:
    """Summarize spend against a cap using exact Decimal arithmetic.

    Raises ValueError for negative, malformed or non-string amounts.
    """
    cap = _parse(cap_usd, "cap_usd")
    if isinstance(settled_items, (str, bytes)) or not hasattr(settled_items, "__iter__"):
        raise ValueError("settled_items must be a list of decimal strings")
    items = [_parse(v, f"settled_items[{i}]") for i, v in enumerate(settled_items)]

    digits = len(cap_usd) + sum(len(v) for v in settled_items) + 10
    ctx = Context(prec=digits, traps=[Inexact])
    spent = Decimal(0)
    for item in items:
        spent = ctx.add(spent, item)
    remaining = ctx.subtract(cap, spent)
    return {
        "cap_usd": format(cap, "f"),
        "spent_usd": format(spent, "f"),
        "remaining_usd": format(remaining, "f"),
        "over_budget": spent > cap,
        "item_count": len(items),
    }
