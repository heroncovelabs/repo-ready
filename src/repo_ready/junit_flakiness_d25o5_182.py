"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_run`` turns one JUnit XML report (a ``<testsuites>`` or a bare
``<testsuite>`` root) into :class:`CaseResult` records using the stdlib
``xml.etree.ElementTree``. Documents containing a ``DOCTYPE`` or ``ENTITY``
declaration are rejected before parsing, so entity-expansion payloads never
reach the XML parser.

``classify_runs`` aggregates results across CI runs ordered oldest first.
Skipped executions are ignored; the remaining pass/fail sequence of each test
is classified as:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures up to the
  latest run (a single pass-to-fail transition);
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run are listed separately, since they have
no pass rate. Pass rates are exact fractions and ``duration_p95`` uses the
nearest-rank method over executed runs. ``render_json`` and
``render_markdown`` emit triage reports ranked by flakiness (number of outcome
flips), then failure count, then test id.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence

PASS = "pass"
FAIL = "fail"
SKIP = "skip"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit report is malformed or unsafe to parse."""


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome from a single run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class FlakinessEntry:
    """Aggregated history of one test across the ordered runs."""

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "flips": self.flips,
            "outcomes": list(self.outcomes),
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "pass_rate_percent": round(float(self.pass_rate) * 100, 2),
            "passes": self.passes,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every test seen across ``run_count`` runs."""

    run_count: int
    tests: tuple[FlakinessEntry, ...]
    skipped: tuple[str, ...]


def parse_junit_run(xml_text: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML report into per-testcase results.

    Raises :class:`JUnitParseError` for DOCTYPE/ENTITY declarations, invalid
    XML, an unexpected root element or a non-numeric ``time`` attribute.
    """
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit report must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"invalid JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    return [_parse_case(case) for case in root.iter("testcase")]


def classify_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate results from runs ordered oldest first into a ranked report."""
    history: dict[str, list[tuple[str, float]]] = {}
    for run in runs:
        for test_id, outcome, duration in _merge_run(run):
            history.setdefault(test_id, []).append((outcome, duration))

    tests: list[FlakinessEntry] = []
    skipped: list[str] = []
    for test_id, entries in history.items():
        executed = [(outcome, duration) for outcome, duration in entries if outcome != SKIP]
        if not executed:
            skipped.append(test_id)
            continue
        tests.append(_summarise(test_id, executed))

    tests.sort(key=lambda t: (-t.flips, -t.failures, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(sorted(skipped)))


def render_json(report: FlakinessReport) -> str:
    """Serialise ``report`` as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "skipped": list(report.skipped),
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in ranking order."""
    lines = [f"## Flaky test triage ({report.run_count} runs)", ""]
    if report.tests:
        lines.append("| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |")
        lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: |")
        for rank, test in enumerate(report.tests, start=1):
            rate = f"{test.passes}/{test.passes + test.failures}"
            lines.append(
                f"| {rank} | `{_escape_cell(test.test_id)}` | {test.classification} "
                f"| {rate} | {test.failures} | {test.flips} | {test.duration_p95:.3f} |"
            )
    else:
        lines.append("No executed tests found.")
    if report.skipped:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped)
    return "\n".join(lines) + "\n"


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}::{name}" if classname else name
    raw_time = case.get("time", "0") or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAIL
    elif case.find("skipped") is not None:
        outcome = SKIP
    else:
        outcome = PASS
    return CaseResult(test_id, outcome, duration)


def _merge_run(run: Iterable[CaseResult]) -> list[tuple[str, str, float]]:
    """Collapse duplicate test ids in one run: fail beats pass beats skip."""
    precedence = {SKIP: 0, PASS: 1, FAIL: 2}
    merged: dict[str, tuple[str, float]] = {}
    for result in run:
        previous = merged.get(result.test_id)
        if previous is None:
            merged[result.test_id] = (result.outcome, result.duration)
            continue
        outcome = max(previous[0], result.outcome, key=precedence.__getitem__)
        merged[result.test_id] = (outcome, max(previous[1], result.duration))
    return [(test_id, outcome, duration) for test_id, (outcome, duration) in merged.items()]


def _summarise(test_id: str, executed: list[tuple[str, float]]) -> FlakinessEntry:
    outcomes = tuple(outcome for outcome, _ in executed)
    passes = outcomes.count(PASS)
    failures = outcomes.count(FAIL)
    flips = sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)

    if failures == 0:
        classification = STABLE_PASS
    elif passes == 0:
        classification = STABLE_FAIL
    elif flips == 1 and outcomes[-1] == FAIL:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return FlakinessEntry(
        test_id=test_id,
        classification=classification,
        outcomes=outcomes,
        passes=passes,
        failures=failures,
        flips=flips,
        pass_rate=Fraction(passes, len(outcomes)),
        duration_p95=_p95([duration for _, duration in executed]),
    )


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
