"""Render a deterministic digest of a swarm run.

Each step result is a dict with ``step_id`` (str), ``status`` (``"accepted"``
or ``"failed"``), ``cost_usd`` (number or decimal string) and ``wall_s``
(non-negative number).  Invalid input raises ``TypeError`` or ``ValueError``.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

ACCEPTED = "accepted"
FAILED = "failed"


def _decimal(value: object, step_id: str, key: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise TypeError(f"step {step_id!r} {key} must be a number")
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise ValueError(f"step {step_id!r} {key} is not a valid number") from None
    if not result.is_finite() or result < 0:
        raise ValueError(f"step {step_id!r} {key} must be finite and non-negative")
    return result


def build_swarm_digest(run_id: str, wave_count: int, step_results: list[dict]) -> dict:
    """Return counts, totals and Markdown summary lines ordered by step_id."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    if isinstance(wave_count, bool) or not isinstance(wave_count, int) or wave_count < 0:
        raise ValueError("wave_count must be a non-negative integer")
    if not isinstance(step_results, list):
        raise TypeError("step_results must be a list")

    rows: list[tuple[str, str, Decimal, Decimal]] = []
    seen: set[str] = set()
    for item in step_results:
        if not isinstance(item, dict):
            raise TypeError("each step result must be a dict")
        unknown = set(item) - {"step_id", "status", "cost_usd", "wall_s"}
        if unknown:
            raise ValueError(f"unknown step keys: {sorted(unknown)}")
        step_id = item.get("step_id")
        if not isinstance(step_id, str) or not step_id.strip():
            raise ValueError("step_id must be a non-empty string")
        if step_id in seen:
            raise ValueError(f"duplicate step_id {step_id!r}")
        seen.add(step_id)
        status = item.get("status")
        if status not in (ACCEPTED, FAILED):
            raise ValueError(f"step {step_id!r} status must be 'accepted' or 'failed'")
        for key in ("cost_usd", "wall_s"):
            if key not in item:
                raise ValueError(f"step {step_id!r} missing {key}")
        cost = _decimal(item["cost_usd"], step_id, "cost_usd")
        wall = _decimal(item["wall_s"], step_id, "wall_s")
        rows.append((step_id, status, cost, wall))

    rows.sort(key=lambda r: r[0])
    accepted = sum(1 for r in rows if r[1] == ACCEPTED)
    failed = len(rows) - accepted
    total = sum((r[2] for r in rows), Decimal("0"))
    max_wall = max((r[3] for r in rows), default=Decimal("0"))

    lines = [
        f"- `{sid}`: {status}, cost ${cost:f}, wall {wall:f}s"
        for sid, status, cost, wall in rows
    ]
    return {
        "run_id": run_id,
        "wave_count": wave_count,
        "step_count": len(rows),
        "accepted_count": accepted,
        "failed_count": failed,
        "total_cost_usd": f"{total:f}",
        "max_wall_s": float(max_wall),
        "summary_lines": lines,
        "markdown": "\n".join(
            [
                f"# Swarm run {run_id}",
                "",
                f"Waves: {wave_count}; accepted: {accepted}; failed: {failed}; "
                f"total cost: ${total:f}; max wall: {float(max_wall)}s",
                "",
                *lines,
            ]
        )
        + "\n",
    }
