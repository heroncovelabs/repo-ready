"""Track the merge-without-repair funnel from JSONL receipts and PR events.

Each campaign moves through five cumulative stages:

1. ``assessment``: the repository was assessed;
2. ``approved``: the proposed work was approved;
3. ``accepted``: the delivered change passed its acceptance check;
4. ``merged_without_repair``: the PR merged and no repair was ever needed;
5. ``repeat_campaign``: the same repository started another campaign after
   that clean merge.

Input is JSON Lines. Every record is an object with string ``repo``,
``campaign`` and ``event`` fields, where ``event`` is one of
``assessment``, ``approved``, ``accepted``, ``merged`` or ``repair``.
Receipts and PR events may live in separate files; records are ordered by the
sequence in which they are read. A ``repair`` event anywhere in a campaign
disqualifies it from the clean-merge stage.

A campaign counts towards a stage only when it also reached every earlier
stage, so the funnel never widens. Malformed lines are reported as errors
with their source and line number instead of aborting the whole parse.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

ASSESSMENT = "assessment"
APPROVED = "approved"
ACCEPTED = "accepted"
MERGED = "merged"
REPAIR = "repair"
EVENT_KINDS = frozenset({ASSESSMENT, APPROVED, ACCEPTED, MERGED, REPAIR})

MERGED_WITHOUT_REPAIR = "merged_without_repair"
REPEAT_CAMPAIGN = "repeat_campaign"
STAGES: tuple[str, ...] = (
    ASSESSMENT,
    APPROVED,
    ACCEPTED,
    MERGED_WITHOUT_REPAIR,
    REPEAT_CAMPAIGN,
)


@dataclass(frozen=True)
class FunnelEvent:
    """A single validated receipt or PR event; ``seq`` is its read order."""

    repo: str
    campaign: str
    kind: str
    seq: int


@dataclass(frozen=True)
class ParseResult:
    """Valid events plus ``source:line: message`` errors for skipped lines."""

    events: tuple[FunnelEvent, ...]
    errors: tuple[str, ...]


@dataclass(frozen=True)
class CampaignProgress:
    """Furthest funnel stage reached by one ``(repo, campaign)`` pair.

    ``stage`` is ``None`` when the campaign has no assessment receipt.
    """

    repo: str
    campaign: str
    stage: str | None
    repaired: bool


@dataclass(frozen=True)
class StageCount:
    """Campaigns reaching a stage and the conversion rates into it.

    ``step_rate`` is relative to the previous stage and ``overall_rate`` to
    the assessment stage; both are ``0.0`` when the denominator is zero.
    """

    stage: str
    count: int
    step_rate: float
    overall_rate: float


@dataclass(frozen=True)
class FunnelReport:
    stages: tuple[StageCount, ...]
    campaigns: tuple[CampaignProgress, ...]

    def count(self, stage: str) -> int:
        for stage_count in self.stages:
            if stage_count.stage == stage:
                return stage_count.count
        raise KeyError(stage)

    def to_dict(self) -> dict[str, object]:
        return {
            "stages": [
                {
                    "stage": s.stage,
                    "count": s.count,
                    "step_rate": s.step_rate,
                    "overall_rate": s.overall_rate,
                }
                for s in self.stages
            ],
            "campaigns": [
                {
                    "repo": c.repo,
                    "campaign": c.campaign,
                    "stage": c.stage,
                    "repaired": c.repaired,
                }
                for c in self.campaigns
            ],
        }


def parse_jsonl(text: str, source: str = "<string>", start_seq: int = 0) -> ParseResult:
    """Parse JSONL records into events numbered from ``start_seq``.

    Blank lines are ignored. Invalid JSON, non-object records, missing or
    non-string fields and unknown event kinds are reported and skipped.
    """
    events: list[FunnelEvent] = []
    errors: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{source}:{line_no}: invalid JSON: {exc.msg}")
            continue
        if not isinstance(record, dict):
            errors.append(f"{source}:{line_no}: record must be a JSON object")
            continue
        missing = [
            key
            for key in ("repo", "campaign", "event")
            if not isinstance(record.get(key), str) or not record[key].strip()
        ]
        if missing:
            errors.append(f"{source}:{line_no}: missing or empty field(s): {', '.join(missing)}")
            continue
        kind = record["event"].strip().lower()
        if kind not in EVENT_KINDS:
            errors.append(f"{source}:{line_no}: unknown event {record['event']!r}")
            continue
        events.append(
            FunnelEvent(
                repo=record["repo"].strip(),
                campaign=record["campaign"].strip(),
                kind=kind,
                seq=start_seq + len(events),
            )
        )
    return ParseResult(tuple(events), tuple(errors))


def load_events(paths: Iterable[str | Path]) -> ParseResult:
    """Read JSONL files in the given order with one continuous sequence."""
    events: list[FunnelEvent] = []
    errors: list[str] = []
    for path in paths:
        path = Path(path)
        result = parse_jsonl(
            path.read_text(encoding="utf-8"), source=str(path), start_seq=len(events)
        )
        events.extend(result.events)
        errors.extend(result.errors)
    return ParseResult(tuple(events), tuple(errors))


def track_funnel(events: Iterable[FunnelEvent]) -> FunnelReport:
    """Compute per-campaign progress and stage counts from ordered events."""
    kinds: dict[tuple[str, str], set[str]] = {}
    first_seq: dict[tuple[str, str], int] = {}
    merge_seq: dict[tuple[str, str], int] = {}
    for event in sorted(events, key=lambda e: e.seq):
        key = (event.repo, event.campaign)
        kinds.setdefault(key, set()).add(event.kind)
        first_seq.setdefault(key, event.seq)
        if event.kind == MERGED:
            merge_seq.setdefault(key, event.seq)

    campaigns: list[CampaignProgress] = []
    for key in sorted(kinds):
        seen = kinds[key]
        repaired = REPAIR in seen
        reached = {
            ASSESSMENT: ASSESSMENT in seen,
            APPROVED: APPROVED in seen,
            ACCEPTED: ACCEPTED in seen,
            MERGED_WITHOUT_REPAIR: MERGED in seen and not repaired,
            REPEAT_CAMPAIGN: key in merge_seq
            and any(
                other[0] == key[0] and other != key and first_seq[other] > merge_seq[key]
                for other in first_seq
            ),
        }
        stage = None
        for name in STAGES:
            if not reached[name]:
                break
            stage = name
        campaigns.append(CampaignProgress(key[0], key[1], stage, repaired))

    counts = [
        sum(1 for c in campaigns if c.stage is not None and STAGES.index(c.stage) >= index)
        for index in range(len(STAGES))
    ]
    stages = tuple(
        StageCount(
            stage=name,
            count=count,
            step_rate=_rate(count, counts[index - 1] if index else count),
            overall_rate=_rate(count, counts[0]),
        )
        for index, (name, count) in enumerate(zip(STAGES, counts))
    )
    return FunnelReport(stages, tuple(campaigns))


def render_markdown(report: FunnelReport) -> str:
    """Render the stage table as Markdown."""
    lines = [
        "| Stage | Campaigns | Step rate | Overall rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for s in report.stages:
        lines.append(f"| {s.stage} | {s.count} | {s.step_rate:.1%} | {s.overall_rate:.1%} |")
    return "\n".join(lines) + "\n"


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0
