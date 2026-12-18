"""Audit per-test durations against slowness and CI time-budget limits.

``analyze_test_durations`` takes a mapping of test id to wall-clock duration in
seconds (for example parsed from a JUnit report or ``pytest --durations``) and
reports the slowest tests, the p95 duration and whether the suite fits within
its CI time budget.

* A test is *slow* when its duration is strictly greater than
  ``slow_threshold_s``.
* The suite is *within budget* when the summed duration is less than or equal
  to ``total_budget_s``.
* ``p95_s`` is the linearly interpolated 95th percentile (``0.0`` when there
  are no tests).

Ordering is deterministic: tests are ranked by descending duration, ties broken
by name.  Only the Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

__all__ = ["SLOWEST_LIMIT", "analyze_test_durations"]

# Maximum number of entries reported in ``slowest``.
SLOWEST_LIMIT = 10


def _check_seconds(value: object, what: str) -> float:
    """Return ``value`` as a float, rejecting bools, non-numbers, NaN/inf and negatives."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"{what} must be a finite non-negative number")
    return seconds


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Linearly interpolated percentile of ``sorted_values`` (``0.0`` when empty)."""
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight


def analyze_test_durations(
    durations_map: Mapping[str, float],
    *,
    slow_threshold_s: float = 5.0,
    total_budget_s: float = 60.0,
) -> dict:
    """Summarise test durations and check them against CI limits.

    Returns a dict with keys:

    * ``test_count``: number of tests analysed.
    * ``total_s``: summed duration of all tests.
    * ``p95_s``: 95th percentile duration.
    * ``slowest``: up to :data:`SLOWEST_LIMIT` ``{"name", "duration_s"}`` dicts,
      slowest first.
    * ``slow_tests``: every test slower than ``slow_threshold_s``, same order.
    * ``slow_threshold_s``, ``total_budget_s``: the limits applied.
    * ``within_budget``: true when ``total_s <= total_budget_s``.
    * ``over_budget_s``: how far ``total_s`` exceeds the budget (``0.0`` if not).
    * ``ok``: true when the suite is within budget and has no slow tests.

    Raises ``ValueError`` when ``durations_map`` is not a mapping of non-empty
    string names to finite non-negative numbers, or when a limit is invalid.
    """
    if not isinstance(durations_map, Mapping):
        raise ValueError("durations_map must be a mapping of test name to seconds")
    slow_threshold = _check_seconds(slow_threshold_s, "slow_threshold_s")
    budget = _check_seconds(total_budget_s, "total_budget_s")

    durations: dict[str, float] = {}
    for name, value in durations_map.items():
        if not isinstance(name, str) or not name:
            raise ValueError("test names must be non-empty strings")
        durations[name] = _check_seconds(value, f"duration of {name!r}")

    ranked = [
        {"name": name, "duration_s": seconds}
        for name, seconds in sorted(durations.items(), key=lambda item: (-item[1], item[0]))
    ]
    slow_tests = [entry for entry in ranked if entry["duration_s"] > slow_threshold]
    total = math.fsum(durations.values())
    within_budget = total <= budget
    return {
        "test_count": len(ranked),
        "total_s": total,
        "p95_s": _percentile(sorted(durations.values()), 0.95),
        "slowest": ranked[:SLOWEST_LIMIT],
        "slow_tests": slow_tests,
        "slow_threshold_s": slow_threshold,
        "total_budget_s": budget,
        "within_budget": within_budget,
        "over_budget_s": max(0.0, total - budget),
        "ok": within_budget and not slow_tests,
    }


def test_analyze_small_suite() -> None:
    result = analyze_test_durations({"a": 1.0, "b": 7.0}, total_budget_s=5.0)
    assert result["slowest"][0] == {"name": "b", "duration_s": 7.0}
    assert result["slow_tests"] == [{"name": "b", "duration_s": 7.0}]
    assert result["over_budget_s"] == 3.0
    assert result["ok"] is False


def test_analyze_empty_suite() -> None:
    result = analyze_test_durations({})
    assert result["p95_s"] == 0.0
    assert result["ok"] is True
