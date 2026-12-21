"""Aggregate miner delivery scorecards for a subnet work queue.

Each delivery record describes one miner task that was handed out from the
public repo or the private repo and, once returned, was Graded::

    {
        "miner": "miner-07",
        "repo": "public",          # "public" or "private"
        "accepted": True,          # Graded outcome
        "wall_time_s": 312.5,      # delivery wall time in seconds
        "estimate_s": 300.0,       # settled estimate in seconds
        "settled_s": 330.0,        # settled wall time in seconds
    }

``build_scorecard`` aggregates, per miner and overall:

* the acceptance rate (accepted Graded deliveries over Graded deliveries),
* the median delivery wall time in seconds,
* the settled-to-estimate ratio (settled seconds over estimated seconds).

Malformed records are skipped and counted rather than raised, and no input
values are echoed into error messages.  Output is independent of input
ordering: miners are sorted by name and every ratio is rounded to four
decimal places.

This module is pure standard library and deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

REPO_PUBLIC = "public"
REPO_PRIVATE = "private"
REPO_KINDS = (REPO_PUBLIC, REPO_PRIVATE)
RATIO_PRECISION = 4


@dataclass(frozen=True)
class MinerDeliveryStats:
    """Aggregated delivery statistics for one miner.

    ``deliveries`` counts every valid record, ``graded`` counts the records
    that carry a Graded outcome, ``accepted`` counts the accepted ones and
    ``acceptance_rate`` is ``accepted / graded`` (``0.0`` when nothing was
    Graded).  ``median_wall_time_s`` is the median delivery wall time over all
    valid records (``0.0`` when there are none) and ``settled_to_estimate`` is
    the summed settled seconds divided by the summed estimate seconds
    (``0.0`` when no positive estimate was recorded).
    """

    miner: str
    deliveries: int
    graded: int
    accepted: int
    acceptance_rate: float
    median_wall_time_s: float
    settled_to_estimate: float
    public_repo_deliveries: int
    private_repo_deliveries: int


@dataclass(frozen=True)
class DeliveryScorecard:
    """Result of :func:`build_scorecard`.

    ``miners`` is sorted by miner name and ``overall`` aggregates every valid
    record.  ``skipped`` counts malformed records.
    """

    miners: tuple[MinerDeliveryStats, ...]
    overall: MinerDeliveryStats
    skipped: int


def build_scorecard(records: Sequence[Mapping[str, Any]]) -> DeliveryScorecard:
    """Aggregate ``records`` into a :class:`DeliveryScorecard`.

    Raises ``TypeError`` if ``records`` is not a sequence of mappings.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")

    grouped: dict[str, list[tuple[bool | None, float, float, float, str]]] = {}
    skipped = 0
    for record in records:
        parsed = _parse_record(record)
        if parsed is None:
            skipped += 1
            continue
        miner, repo, accepted, wall_time, estimate, settled = parsed
        grouped.setdefault(miner, []).append((accepted, wall_time, estimate, settled, repo))

    miners = tuple(
        _stats(miner, grouped[miner]) for miner in sorted(grouped)
    )
    overall = _stats("overall", [entry for miner in sorted(grouped) for entry in grouped[miner]])
    return DeliveryScorecard(miners=miners, overall=overall, skipped=skipped)


def render_scorecard_markdown(scorecard: DeliveryScorecard) -> str:
    """Render a :class:`DeliveryScorecard` as markdown.

    The rendered text uses only public repo / private repo / Graded wording and
    is signed by The Ormas team.
    """
    overall = scorecard.overall
    lines = [
        "# Miner delivery scorecard",
        "",
        f"**Overall acceptance rate: {_percent(overall.acceptance_rate)}**"
        f" ({overall.accepted}/{overall.graded} Graded deliveries accepted)",
        "",
        f"- Median delivery wall time: {overall.median_wall_time_s:.1f}s",
        f"- Settled-to-estimate ratio: {overall.settled_to_estimate:.4f}",
        f"- Public repo deliveries: {overall.public_repo_deliveries}",
        f"- Private repo deliveries: {overall.private_repo_deliveries}",
    ]
    if scorecard.skipped:
        lines.append(f"- Malformed records skipped: {scorecard.skipped}")

    lines += [
        "",
        "## Miners",
        "",
        "| Miner | Deliveries | Graded | Accepted | Acceptance rate | Median wall time (s)"
        " | Settled-to-estimate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if scorecard.miners:
        for stats in scorecard.miners:
            lines.append(
                f"| {_cell(stats.miner)} | {stats.deliveries} | {stats.graded}"
                f" | {stats.accepted} | {_percent(stats.acceptance_rate)}"
                f" | {stats.median_wall_time_s:.1f} | {stats.settled_to_estimate:.4f} |"
            )
    else:
        lines.append("| _no valid deliveries_ | 0 | 0 | 0 | 0.0% | 0.0 | 0.0000 |")

    lines += ["", "_Signed: The Ormas team._"]
    return "\n".join(lines) + "\n"


def median(values: Sequence[float]) -> float:
    """Median of ``values`` (``0.0`` when empty), averaging the middle pair."""
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _parse_record(
    record: object,
) -> tuple[str, str, bool | None, float, float, float] | None:
    """Return ``(miner, repo, accepted, wall_time, estimate, settled)`` or ``None``."""
    if not isinstance(record, Mapping):
        return None
    miner = record.get("miner")
    if not isinstance(miner, str) or not miner.strip():
        return None
    repo = record.get("repo")
    if not isinstance(repo, str) or repo.strip().lower() not in REPO_KINDS:
        return None
    wall_time = _number(record.get("wall_time_s"))
    if wall_time is None:
        return None
    estimate = _number(record.get("estimate_s"))
    if estimate is None:
        return None
    settled = _number(record.get("settled_s"))
    if settled is None:
        return None
    accepted = record.get("accepted")
    if accepted is not None and not isinstance(accepted, bool):
        return None
    return miner.strip(), repo.strip().lower(), accepted, wall_time, estimate, settled


def _number(value: object) -> float | None:
    """Return ``value`` as a finite non-negative float, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _stats(
    miner: str, entries: Sequence[tuple[bool | None, float, float, float, str]]
) -> MinerDeliveryStats:
    """Aggregate parsed ``entries`` into :class:`MinerDeliveryStats`."""
    graded = sum(1 for entry in entries if entry[0] is not None)
    accepted = sum(1 for entry in entries if entry[0] is True)
    estimate_total = math.fsum(entry[2] for entry in entries)
    settled_total = math.fsum(entry[3] for entry in entries)
    return MinerDeliveryStats(
        miner=miner,
        deliveries=len(entries),
        graded=graded,
        accepted=accepted,
        acceptance_rate=round(accepted / graded, RATIO_PRECISION) if graded else 0.0,
        median_wall_time_s=median([entry[1] for entry in entries]),
        settled_to_estimate=(
            round(settled_total / estimate_total, RATIO_PRECISION) if estimate_total > 0 else 0.0
        ),
        public_repo_deliveries=sum(1 for entry in entries if entry[4] == REPO_PUBLIC),
        private_repo_deliveries=sum(1 for entry in entries if entry[4] == REPO_PRIVATE),
    )


def _percent(rate: float) -> str:
    """Format ``rate`` as a one-decimal percentage."""
    return f"{rate * 100:.1f}%"


def _cell(text: str) -> str:
    """Escape ``text`` for use inside a markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
