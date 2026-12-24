"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` reads one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) with the stdlib ``xml.etree.ElementTree``. Documents that
declare a DOCTYPE or ENTITY are rejected before parsing, so entity expansion
attacks fail closed; malformed XML is rejected too.

``aggregate_runs`` combines parsed reports from CI runs ordered oldest first.
Skipped executions are ignored for classification; the executed outcomes of
each test decide its class:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition ending in the latest execution;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run they appeared in are listed separately
as ``skipped_only``. Pass rates are exact :class:`fractions.Fraction` values
and duration p95 uses the nearest-rank method over executed durations.

``render_json`` and ``render_markdown`` emit triage output ranked by flip rate
(outcome changes per consecutive pair of executions), then failure count,
then test id, so the output is byte-for-byte deterministic.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from xml.parsers import expat

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

# Higher rank wins when a test id appears more than once in a single run.
_OUTCOME_RANK = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class TestOutcome:
    """Result of one test in one run; ``duration`` is in seconds."""

    __test__ = False  # Not a pytest test class despite the name.

    outcome: str
    duration: float


@dataclass(frozen=True)
class TestSummary:
    """Aggregated history of one test across all runs it executed in."""

    __test__ = False

    test_id: str
    classification: str
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked summaries plus the ids of tests that never executed."""

    run_count: int
    tests: tuple[TestSummary, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> dict[str, TestOutcome]:
    """Parse one JUnit XML report into ``{test_id: TestOutcome}``.

    The test id is ``classname::name`` (just ``name`` without a classname).
    A ``<failure>`` or ``<error>`` child marks a failure and ``<skipped>``
    marks a skip. Raises :class:`JUnitParseError` for DOCTYPE/ENTITY
    declarations, malformed XML or an unexpected root element.
    """
    raw = document.encode("utf-8") if isinstance(document, str) else document
    _reject_declarations(raw)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, TestOutcome] = {}
    for case in root.iter("testcase"):
        name = case.get("name", "")
        classname = case.get("classname", "")
        test_id = f"{classname}::{name}" if classname else name
        current = TestOutcome(_case_outcome(case), _parse_duration(case.get("time")))
        previous = results.get(test_id)
        if previous is None or _OUTCOME_RANK[current.outcome] > _OUTCOME_RANK[previous.outcome]:
            results[test_id] = current
    return results


def aggregate_runs(runs: Sequence[Mapping[str, TestOutcome]]) -> FlakinessReport:
    """Classify every test across ``runs``, which are ordered oldest first."""
    observations: dict[str, list[TestOutcome]] = {}
    for run in runs:
        for test_id, result in run.items():
            observations.setdefault(test_id, []).append(result)

    summaries: list[TestSummary] = []
    skipped_only: list[str] = []
    for test_id, results in observations.items():
        executed = [result for result in results if result.outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        history = tuple(result.outcome for result in executed)
        passed = history.count(PASSED)
        flips = sum(1 for before, after in zip(history, history[1:]) if before != after)
        summaries.append(
            TestSummary(
                test_id=test_id,
                classification=_classify(history),
                history=history,
                passed=passed,
                failed=len(history) - passed,
                skipped=len(results) - len(executed),
                pass_rate=Fraction(passed, len(history)),
                flip_rate=Fraction(flips, len(history) - 1) if len(history) > 1 else Fraction(0),
                duration_p95=_p95([result.duration for result in executed]),
            )
        )

    summaries.sort(key=lambda s: (-s.flip_rate, -s.failed, s.test_id))
    return FlakinessReport(len(runs), tuple(summaries), tuple(sorted(skipped_only)))


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents ordered oldest first and aggregate them."""
    return aggregate_runs([parse_junit_xml(document) for document in documents])


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-ready dict; exact rates are given as ``"n/d"`` strings."""
    return {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "test_id": s.test_id,
                "classification": s.classification,
                "history": list(s.history),
                "passed": s.passed,
                "failed": s.failed,
                "skipped": s.skipped,
                "pass_rate": _fraction_text(s.pass_rate),
                "flip_rate": _fraction_text(s.flip_rate),
                "duration_p95": s.duration_p95,
            }
            for s in report.tests
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Serialise the report as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Class | Pass rate | Flip rate | Failures | Skipped | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, s in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(s.test_id)}` | {s.classification} "
            f"| {s.passed}/{s.passed + s.failed} ({float(s.pass_rate):.1%}) "
            f"| {_fraction_text(s.flip_rate)} | {s.failed} | {s.skipped} "
            f"| {s.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"


def _reject_declarations(raw: bytes) -> None:
    # Pre-scan with expat so declarations are caught in any document encoding.
    def forbid(*_args: object) -> None:
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")

    scanner = expat.ParserCreate()
    scanner.StartDoctypeDeclHandler = forbid
    scanner.EntityDeclHandler = forbid
    try:
        scanner.Parse(raw, True)
    except expat.ExpatError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc


def _case_outcome(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return FAILED
    if case.find("skipped") is not None:
        return SKIPPED
    return PASSED


def _parse_duration(value: str | None) -> float:
    try:
        duration = float(value) if value else 0.0
    except ValueError as exc:
        raise JUnitParseError(f"invalid testcase time {value!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid testcase time {value!r}")
    return duration


def _classify(history: tuple[str, ...]) -> str:
    if FAILED not in history:
        return STABLE_PASS
    if PASSED not in history:
        return STABLE_FAIL
    if PASSED not in history[history.index(FAILED) :]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
