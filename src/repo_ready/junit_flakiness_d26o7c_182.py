"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) with :mod:`xml.etree.ElementTree`.  Documents carrying a
DOCTYPE or ENTITY declaration are rejected before the tree is built, so entity
expansion and external references never happen (fail-closed).

``classify_runs`` aggregates results from CI runs ordered oldest to newest.
Skipped runs and runs in which a test is absent are ignored for the verdict;
over the remaining executed runs a test is:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: it was never executed (only skipped).

Pass rates and flakiness are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method over executed runs.  ``to_json`` and
``to_markdown`` rank tests by flakiness, then failure count, then test id.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence
from xml.parsers import expat

PASS = "pass"
FAIL = "fail"
SKIP = "skip"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
SKIPPED = "skipped"

STATUSES = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, SKIPPED)

# When a test appears several times in one run (e.g. reruns), the worst wins.
_OUTCOME_SEVERITY = {SKIP: 0, PASS: 1, FAIL: 2}


class JUnitParseError(ValueError):
    """Raised when a report is not well-formed JUnit XML."""


class UnsafeXMLError(JUnitParseError):
    """Raised when a report contains a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class TestResult:
    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    test_id: str
    status: str
    runs_seen: int
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction | None
    flakiness: Fraction
    duration_p95: float
    last_outcome: str


def _reject_declarations(data: str | bytes) -> None:
    """Scan with expat and raise on any DOCTYPE or ENTITY declaration."""

    def reject(*_args: object) -> None:
        raise UnsafeXMLError("DOCTYPE/ENTITY declarations are not allowed")

    scanner = expat.ParserCreate()
    scanner.StartDoctypeDeclHandler = reject
    scanner.EntityDeclHandler = reject
    scanner.UnparsedEntityDeclHandler = reject
    scanner.ExternalEntityRefHandler = reject
    try:
        scanner.Parse(data, True)
    except expat.ExpatError as exc:
        raise JUnitParseError(f"malformed XML: {exc}") from exc


def _outcome(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return FAIL
    if case.find("skipped") is not None:
        return SKIP
    return PASS


def _duration(case: ET.Element, test_id: str) -> float:
    raw = case.get("time", "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}") from exc
    if value < 0 or value != value:
        raise JUnitParseError(f"invalid time {raw!r} for {test_id}")
    return value


def parse_junit_xml(data: str | bytes) -> list[TestResult]:
    """Parse one JUnit XML report into test results in document order."""
    _reject_declarations(data)
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results = []
    for case in root.iter("testcase"):
        name = case.get("name", "").strip()
        if not name:
            raise JUnitParseError("testcase without a name")
        classname = case.get("classname", "").strip()
        test_id = f"{classname}::{name}" if classname else name
        results.append(TestResult(test_id, _outcome(case), _duration(case, test_id)))
    return results


def _p95(durations: Sequence[float]) -> float:
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n), nearest rank
    return ordered[rank - 1]


def _status(executed: Sequence[str]) -> str:
    if not executed:
        return SKIPPED
    if FAIL not in executed:
        return STABLE_PASS
    if PASS not in executed:
        return STABLE_FAIL
    first_fail = executed.index(FAIL)
    if PASS not in executed[first_fail:]:
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> list[TestStats]:
    """Classify every test seen across ``runs`` (ordered oldest to newest)."""
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        per_run: dict[str, TestResult] = {}
        for result in run:
            seen = per_run.get(result.test_id)
            if seen is None or (
                _OUTCOME_SEVERITY[result.outcome] > _OUTCOME_SEVERITY[seen.outcome]
            ):
                per_run[result.test_id] = result
        for test_id, result in per_run.items():
            history.setdefault(test_id, []).append(result)

    stats = []
    for test_id, results in history.items():
        executed = [r for r in results if r.outcome != SKIP]
        outcomes = [r.outcome for r in executed]
        passes = outcomes.count(PASS)
        transitions = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
        stats.append(
            TestStats(
                test_id=test_id,
                status=_status(outcomes),
                runs_seen=len(results),
                passes=passes,
                failures=len(outcomes) - passes,
                skips=len(results) - len(executed),
                pass_rate=Fraction(passes, len(outcomes)) if outcomes else None,
                flakiness=(
                    Fraction(transitions, len(outcomes) - 1)
                    if len(outcomes) > 1
                    else Fraction(0)
                ),
                duration_p95=_p95([r.duration for r in executed]),
                last_outcome=results[-1].outcome,
            )
        )
    return rank_stats(stats)


def rank_stats(stats: Sequence[TestStats]) -> list[TestStats]:
    """Order by flakiness, then failure count (both descending), then test id."""
    return sorted(stats, key=lambda s: (-s.flakiness, -s.failures, s.test_id))


def analyze_reports(reports: Sequence[str | bytes]) -> list[TestStats]:
    """Parse one JUnit XML report per run (oldest first) and classify them."""
    return classify_runs([parse_junit_xml(report) for report in reports])


def _fraction_text(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"


def to_json(stats: Sequence[TestStats]) -> str:
    """Render ranked stats and per-status counts as deterministic JSON."""
    ranked = rank_stats(stats)
    tests = [
        {
            "rank": index,
            "test_id": s.test_id,
            "status": s.status,
            "runs_seen": s.runs_seen,
            "passes": s.passes,
            "failures": s.failures,
            "skips": s.skips,
            "pass_rate": None if s.pass_rate is None else round(float(s.pass_rate), 6),
            "pass_rate_exact": _fraction_text(s.pass_rate),
            "flakiness": round(float(s.flakiness), 6),
            "flakiness_exact": _fraction_text(s.flakiness),
            "duration_p95": s.duration_p95,
            "last_outcome": s.last_outcome,
        }
        for index, s in enumerate(ranked, start=1)
    ]
    summary = {status: sum(1 for s in ranked if s.status == status) for status in STATUSES}
    return json.dumps({"summary": summary, "tests": tests}, indent=2, sort_keys=True)


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(stats: Sequence[TestStats]) -> str:
    """Render ranked stats as a Markdown triage table."""
    lines = [
        "| Rank | Test | Status | Pass rate | Failures | Flakiness | Runs | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for index, s in enumerate(rank_stats(stats), start=1):
        pass_rate = (
            "n/a"
            if s.pass_rate is None
            else f"{float(s.pass_rate) * 100:.2f}% ({_fraction_text(s.pass_rate)})"
        )
        lines.append(
            f"| {index} | {_md_cell(s.test_id)} | {s.status} | {pass_rate} "
            f"| {s.failures} | {float(s.flakiness):.2f} | {s.runs_seen} "
            f"| {s.duration_p95:.3f} |"
        )
    if not stats:
        lines.append("")
        lines.append("_No test cases found._")
    return "\n".join(lines) + "\n"
