"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

``parse_junit_xml`` reads one JUnit XML document (a ``<testsuites>`` or a bare
``<testsuite>`` root) with the stdlib :mod:`xml.etree.ElementTree` parser.
Documents carrying a ``DOCTYPE`` or ``ENTITY`` declaration are rejected before
parsing (fail-closed), so entity-expansion payloads never reach the parser.

``classify_runs`` aggregates the parsed outcomes of CI runs ordered from oldest
to newest.  Skipped executions are ignored for classification; a test that
was only ever skipped is reported in ``skipped_only``.  Every other test is
classified from its ordered pass/fail sequence:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

``to_json`` and ``to_markdown`` render the report deterministically, ranked by
flakiness (flip rate), then failure count, then test id.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import asdict, dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECL = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is malformed or unsafe."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test case within a single run."""

    test_id: str
    outcome: str
    duration_s: float


@dataclass(frozen=True)
class CaseStats:
    """Aggregated outcomes of one test across all runs."""

    test_id: str
    classification: str
    runs: int
    passes: int
    failures: int
    skips: int
    pass_rate: float
    flips: int
    flip_rate: float
    duration_p95_s: float


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`classify_runs`; ``tests`` is in triage rank order."""

    run_count: int
    tests: tuple[CaseStats, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into per-test results sorted by test id.

    A test id is ``classname::name`` (or ``name`` when there is no
    classname).  Duplicate ids within one document are merged: the most
    severe outcome wins (failed > passed > skipped) and durations are summed.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("document is not valid UTF-8") from exc
    if _FORBIDDEN_DECL.search(document):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError("malformed XML") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError("root element must be testsuites or testsuite")

    merged: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_case(case)
        previous = merged.get(result.test_id)
        if previous is not None:
            outcome = max(previous.outcome, result.outcome, key=_OUTCOME_SEVERITY.__getitem__)
            result = CaseResult(
                result.test_id, outcome, previous.duration_s + result.duration_s
            )
        merged[result.test_id] = result
    return tuple(merged[test_id] for test_id in sorted(merged))


def _parse_case(case: ET.Element) -> CaseResult:
    name = (case.get("name") or "").strip()
    if not name:
        raise JUnitParseError("testcase is missing a name")
    classname = (case.get("classname") or "").strip()
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time") or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError("testcase time is not a number") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError("testcase time must be finite and non-negative")

    if case.find("failure") is not None or case.find("error") is not None:
        outcome = FAILED
    elif case.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, duration)


def classify_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML ``runs`` (oldest first) and classify every test."""
    history: dict[str, list[CaseResult]] = {}
    for document in runs:
        for result in parse_junit_xml(document):
            history.setdefault(result.test_id, []).append(result)

    tests: list[CaseStats] = []
    skipped_only: list[str] = []
    for test_id in sorted(history):
        results = history[test_id]
        executed = [r for r in results if r.outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        tests.append(_aggregate(test_id, executed, skips=len(results) - len(executed)))

    tests.sort(key=lambda t: (-t.flip_rate, -t.failures, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def _aggregate(test_id: str, executed: list[CaseResult], *, skips: int) -> CaseStats:
    outcomes = [r.outcome for r in executed]
    passes = outcomes.count(PASSED)
    failures = len(outcomes) - passes
    flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    return CaseStats(
        test_id=test_id,
        classification=_classify(outcomes),
        runs=len(outcomes),
        passes=passes,
        failures=failures,
        skips=skips,
        pass_rate=round(passes / len(outcomes), 6),
        flips=flips,
        flip_rate=round(flips / (len(outcomes) - 1), 6) if len(outcomes) > 1 else 0.0,
        duration_p95_s=_percentile([r.duration_s for r in executed], 0.95),
    )


def _classify(outcomes: list[str]) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if first_failure > 0 and PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _percentile(values: list[float], fraction: float) -> float:
    """Linearly interpolated percentile of non-empty ``values``."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    value = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    return round(value, 6)


def to_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic, key-sorted JSON."""
    return json.dumps(asdict(report), indent=2, sort_keys=True)


def to_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in rank order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | Runs | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        test_id = stats.test_id.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {stats.classification} | {stats.pass_rate:.2%} "
            f"| {stats.failures} | {stats.flips} | {stats.runs} | {stats.duration_p95_s:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"
