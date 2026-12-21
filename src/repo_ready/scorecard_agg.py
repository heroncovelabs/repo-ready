"""Deterministic funnel scorecard aggregation over job ledger records.

``aggregate_ledger_records`` folds a sequence of ledger records (plain
mappings, e.g. parsed JSON lines) into a :class:`FunnelScorecard`, and
``render_scorecard_markdown`` turns that scorecard into a compact Markdown
report.  Each record is read through a small, fixed set of keys:

``status``
    ``"accepted"`` (case-insensitive) marks an accepted job; any other value,
    or none at all, counts as a miss.
``miss_class``
    Label for a missed job.  Labels are normalized to a short slug; missing
    labels become ``"unclassified"`` and labels that are not slug-like become
    ``"unrecognized"`` so free-form text is never echoed into reports.
``settled_cost``
    Non-negative finite number.
``wall_time_s``
    Non-negative finite number of seconds.

Records that are not mappings are counted as malformed and skipped; field
values of the wrong type are ignored.  No other record fields are read, so
unrelated (possibly sensitive) data never reaches the scorecard.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

ACCEPTED_STATUS = "accepted"
UNCLASSIFIED = "unclassified"
UNRECOGNIZED = "unrecognized"

_LABEL_RE = re.compile(r"[a-z0-9][a-z0-9_.:-]{0,63}")


@dataclass(frozen=True)
class NumericSummary:
    """Summary statistics over the valid samples of one numeric field.

    ``mean``, ``p50``, ``minimum`` and ``maximum`` are ``None`` when there are
    no samples.
    """

    count: int = 0
    total: float = 0.0
    mean: float | None = None
    p50: float | None = None
    minimum: float | None = None
    maximum: float | None = None


@dataclass(frozen=True)
class FunnelScorecard:
    """Aggregated funnel metrics for a batch of ledger records.

    ``acceptance_rate`` is ``accepted / total_records`` and ``None`` when there
    are no valid records.  ``miss_classes`` holds ``(label, count)`` pairs
    sorted by descending count, then label.
    """

    total_records: int = 0
    malformed_records: int = 0
    accepted: int = 0
    missed: int = 0
    acceptance_rate: float | None = None
    settled_cost: NumericSummary = field(default_factory=NumericSummary)
    wall_time_s: NumericSummary = field(default_factory=NumericSummary)
    miss_classes: tuple[tuple[str, int], ...] = ()


def aggregate_ledger_records(records: Sequence[Mapping[str, Any]]) -> FunnelScorecard:
    """Aggregate ``records`` into a :class:`FunnelScorecard`.

    The result depends only on the multiset of records, not on their order.
    Raises ``TypeError`` if ``records`` is not a sequence (strings and bytes
    are rejected too).
    """
    if isinstance(records, (str, bytes, bytearray)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")

    malformed = 0
    accepted = 0
    costs: list[float] = []
    wall_times: list[float] = []
    misses: Counter[str] = Counter()

    for record in records:
        if not isinstance(record, Mapping):
            malformed += 1
            continue
        if _is_accepted(record.get("status")):
            accepted += 1
        else:
            misses[_miss_label(record.get("miss_class"))] += 1
        cost = _as_sample(record.get("settled_cost"))
        if cost is not None:
            costs.append(cost)
        wall_time = _as_sample(record.get("wall_time_s"))
        if wall_time is not None:
            wall_times.append(wall_time)

    total = len(records) - malformed
    return FunnelScorecard(
        total_records=total,
        malformed_records=malformed,
        accepted=accepted,
        missed=total - accepted,
        acceptance_rate=accepted / total if total else None,
        settled_cost=_summarize(costs),
        wall_time_s=_summarize(wall_times),
        miss_classes=tuple(sorted(misses.items(), key=lambda item: (-item[1], item[0]))),
    )


def render_scorecard_markdown(scorecard: FunnelScorecard) -> str:
    """Render ``scorecard`` as deterministic Markdown ending with a newline."""
    if not isinstance(scorecard, FunnelScorecard):
        raise TypeError("scorecard must be a FunnelScorecard")

    cost = scorecard.settled_cost
    wall = scorecard.wall_time_s
    lines = [
        "## Funnel scorecard",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Records | {scorecard.total_records} |",
        f"| Malformed records skipped | {scorecard.malformed_records} |",
        f"| Accepted | {scorecard.accepted} |",
        f"| Missed | {scorecard.missed} |",
        f"| Acceptance rate | {_percent(scorecard.acceptance_rate)} |",
        "",
        "### Settled cost",
        "",
        "| Samples | Total | Average | p50 |",
        "| ---: | ---: | ---: | ---: |",
        f"| {cost.count} | {_number(cost.total)} | {_number(cost.mean)} | {_number(cost.p50)} |",
        "",
        "### Wall time (s)",
        "",
        "| Samples | Total | Average | p50 | Min | Max |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| {wall.count} | {_number(wall.total)} | {_number(wall.mean)} | {_number(wall.p50)}"
        f" | {_number(wall.minimum)} | {_number(wall.maximum)} |",
        "",
        "### Miss classes",
        "",
    ]
    if scorecard.miss_classes:
        lines += ["| Class | Count | Share of misses |", "| --- | ---: | ---: |"]
        for label, count in scorecard.miss_classes:
            share = count / scorecard.missed if scorecard.missed else None
            lines.append(f"| `{label}` | {count} | {_percent(share)} |")
    else:
        lines.append("_No misses._")
    return "\n".join(lines) + "\n"


def _is_accepted(status: Any) -> bool:
    return isinstance(status, str) and status.strip().lower() == ACCEPTED_STATUS


def _miss_label(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        return UNCLASSIFIED
    label = re.sub(r"\s+", "_", value.strip().lower())
    return label if _LABEL_RE.fullmatch(label) else UNRECOGNIZED


def _as_sample(value: Any) -> float | None:
    """Return ``value`` as a float if it is a non-negative finite real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _summarize(values: list[float]) -> NumericSummary:
    if not values:
        return NumericSummary()
    total = math.fsum(values)
    return NumericSummary(
        count=len(values),
        total=total,
        mean=total / len(values),
        p50=statistics.median(sorted(values)),
        minimum=min(values),
        maximum=max(values),
    )


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"
