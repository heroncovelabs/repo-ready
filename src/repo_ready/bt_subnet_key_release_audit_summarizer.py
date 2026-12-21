"""Summarize private repo key-release audit events.

A Graded job on a private repo needs a read key before work can start. Each
key-release request may take several attempts; every attempt writes one audit
event. An event is a mapping with these fields:

* ``release_id``: non-empty string identifying one key-release request;
* ``repo``: non-empty string naming the private repo;
* ``visibility``: ``"private repo"`` or ``"public repo"``;
* ``attempt``: integer attempt number, starting at 1;
* ``outcome``: ``"released"``, ``"failed"`` (transient, may be retried) or
  ``"refused"`` (terminal);
* ``reason``: non-empty string, required when ``outcome`` is ``"refused"``
  and optional otherwise.

Public repo events are counted and skipped, because a public repo never
needs a key release. Within one release, attempts must be numbered
``1..n`` without gaps or duplicates, must all name the same repo, and only the
last attempt may be ``released`` or ``refused``. Any violation raises
``ValueError`` naming the offending event or release, so a malformed audit log
never yields a misleading summary.

The summary reports per-attempt and final outcome counts, how many releases
recovered after a failed attempt, and how often each refusal reason occurred.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

RELEASED = "released"
FAILED = "failed"
REFUSED = "refused"
OUTCOMES: tuple[str, ...] = (RELEASED, FAILED, REFUSED)
TERMINAL_OUTCOMES = frozenset({RELEASED, REFUSED})

PRIVATE_REPO = "private repo"
PUBLIC_REPO = "public repo"
VISIBILITIES = frozenset({PRIVATE_REPO, PUBLIC_REPO})

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class KeyReleaseEvent:
    """One validated private repo key-release attempt."""

    release_id: str
    repo: str
    attempt: int
    outcome: str
    reason: str | None


@dataclass(frozen=True)
class RetryRecovery:
    """How releases fared across retries.

    ``first_attempt`` released on attempt 1; ``recovered`` released after at
    least one failed attempt; ``unrecovered`` ended on a failed attempt after
    retrying; ``refused_after_retry`` was refused after a failed attempt.
    ``recovery_rate`` is ``recovered`` over every release that saw a failure,
    or ``0.0`` when none did.
    """

    first_attempt: int
    recovered: int
    unrecovered: int
    refused_after_retry: int
    recovery_rate: float


@dataclass(frozen=True)
class KeyReleaseSummary:
    """Aggregated view of private repo key-release audit events.

    ``attempt_outcomes`` counts every attempt; ``final_outcomes`` counts each
    release by its last attempt. ``refusal_reasons`` is sorted by descending
    count, then reason.
    """

    total_events: int
    skipped_public_repo_events: int
    total_releases: int
    attempt_outcomes: tuple[tuple[str, int], ...]
    final_outcomes: tuple[tuple[str, int], ...]
    retry: RetryRecovery
    refusal_reasons: tuple[tuple[str, int], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "total_events": self.total_events,
            "skipped_public_repo_events": self.skipped_public_repo_events,
            "total_releases": self.total_releases,
            "attempt_outcomes": dict(self.attempt_outcomes),
            "final_outcomes": dict(self.final_outcomes),
            "retry": {
                "first_attempt": self.retry.first_attempt,
                "recovered": self.retry.recovered,
                "unrecovered": self.retry.unrecovered,
                "refused_after_retry": self.retry.refused_after_retry,
                "recovery_rate": self.retry.recovery_rate,
            },
            "refusal_reasons": [
                {"reason": reason, "count": count} for reason, count in self.refusal_reasons
            ],
        }


def parse_event(record: Mapping[str, object], index: int = 0) -> KeyReleaseEvent | None:
    """Validate one audit record; return ``None`` for a public repo event.

    ``index`` only labels error messages. Raises ``ValueError`` on any
    missing, mistyped or unknown field.
    """
    if not isinstance(record, Mapping):
        raise ValueError(f"event {index}: must be a mapping")
    fields: dict[str, str] = {}
    for key in ("release_id", "repo", "visibility", "outcome"):
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"event {index}: {key!r} must be a non-empty string")
        fields[key] = value.strip()

    visibility = fields["visibility"].lower()
    if visibility not in VISIBILITIES:
        raise ValueError(f"event {index}: unknown visibility {fields['visibility']!r}")
    outcome = fields["outcome"].lower()
    if outcome not in OUTCOMES:
        raise ValueError(f"event {index}: unknown outcome {fields['outcome']!r}")

    attempt = record.get("attempt")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        raise ValueError(f"event {index}: 'attempt' must be an integer >= 1")

    reason = record.get("reason")
    if reason is not None and (not isinstance(reason, str) or not reason.strip()):
        raise ValueError(f"event {index}: 'reason' must be a non-empty string when set")
    if outcome == REFUSED and reason is None:
        raise ValueError(f"event {index}: refused events need a 'reason'")

    if visibility == PUBLIC_REPO:
        return None
    return KeyReleaseEvent(
        release_id=fields["release_id"],
        repo=fields["repo"],
        attempt=attempt,
        outcome=outcome,
        reason=reason.strip() if isinstance(reason, str) else None,
    )


def summarize(records: Iterable[Mapping[str, object]]) -> KeyReleaseSummary:
    """Validate audit records and summarize the private repo key releases."""
    total = 0
    skipped = 0
    releases: dict[str, list[KeyReleaseEvent]] = {}
    for index, record in enumerate(records):
        total += 1
        event = parse_event(record, index)
        if event is None:
            skipped += 1
            continue
        releases.setdefault(event.release_id, []).append(event)

    attempt_counts: Counter[str] = Counter()
    final_counts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    first_attempt = recovered = unrecovered = refused_after_retry = 0
    for release_id in sorted(releases):
        attempts = _ordered_attempts(release_id, releases[release_id])
        for event in attempts:
            attempt_counts[event.outcome] += 1
        final = attempts[-1]
        final_counts[final.outcome] += 1
        if final.outcome == REFUSED and final.reason is not None:
            reasons[final.reason] += 1
        retried = len(attempts) > 1
        if final.outcome == RELEASED:
            if retried:
                recovered += 1
            else:
                first_attempt += 1
        elif final.outcome == FAILED and retried:
            unrecovered += 1
        elif final.outcome == REFUSED and retried:
            refused_after_retry += 1

    saw_failure = sum(
        1 for events in releases.values() if any(e.outcome == FAILED for e in events)
    )
    return KeyReleaseSummary(
        total_events=total,
        skipped_public_repo_events=skipped,
        total_releases=len(releases),
        attempt_outcomes=tuple((o, attempt_counts[o]) for o in OUTCOMES),
        final_outcomes=tuple((o, final_counts[o]) for o in OUTCOMES),
        retry=RetryRecovery(
            first_attempt=first_attempt,
            recovered=recovered,
            unrecovered=unrecovered,
            refused_after_retry=refused_after_retry,
            recovery_rate=_rate(recovered, saw_failure),
        ),
        refusal_reasons=tuple(sorted(reasons.items(), key=lambda item: (-item[1], item[0]))),
    )


def render_markdown(summary: KeyReleaseSummary) -> str:
    """Render the summary as a Markdown report signed by the Ormas team."""
    lines = [
        "# Private repo key-release audit summary",
        "",
        f"- Events: {summary.total_events}"
        f" ({summary.skipped_public_repo_events} public repo events skipped)",
        f"- Releases: {summary.total_releases}",
        "",
        "| Outcome | Attempts | Releases |",
        "| --- | ---: | ---: |",
    ]
    finals = dict(summary.final_outcomes)
    for outcome, count in summary.attempt_outcomes:
        lines.append(f"| {outcome} | {count} | {finals[outcome]} |")
    retry = summary.retry
    lines += [
        "",
        "## Retry recovery",
        "",
        f"- Released on first attempt: {retry.first_attempt}",
        f"- Recovered after retry: {retry.recovered}",
        f"- Unrecovered after retry: {retry.unrecovered}",
        f"- Refused after retry: {retry.refused_after_retry}",
        f"- Recovery rate: {retry.recovery_rate:.1%}",
        "",
        "## Refusal reasons",
        "",
    ]
    if summary.refusal_reasons:
        lines += ["| Reason | Releases |", "| --- | ---: |"]
        lines += [f"| {reason} | {count} |" for reason, count in summary.refusal_reasons]
    else:
        lines.append("No refusals.")
    lines += ["", f"-- {SIGNATURE}"]
    return "\n".join(lines) + "\n"


def _ordered_attempts(release_id: str, events: list[KeyReleaseEvent]) -> list[KeyReleaseEvent]:
    """Sort a release's attempts and check they form a consistent sequence."""
    attempts = sorted(events, key=lambda e: e.attempt)
    if len({e.repo for e in attempts}) > 1:
        raise ValueError(f"release {release_id!r}: attempts name different repos")
    numbers = [e.attempt for e in attempts]
    if numbers != list(range(1, len(numbers) + 1)):
        raise ValueError(f"release {release_id!r}: attempts must be numbered 1..n, got {numbers}")
    for event in attempts[:-1]:
        if event.outcome in TERMINAL_OUTCOMES:
            raise ValueError(
                f"release {release_id!r}: attempt {event.attempt} is {event.outcome}"
                " but later attempts follow"
            )
    return attempts


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0
