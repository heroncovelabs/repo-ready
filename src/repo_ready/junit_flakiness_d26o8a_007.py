"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``), given oldest first.  Every test seen in at least one run is
classified from its executed (non-skipped) outcomes, in run order:

* ``stable_pass`` -- every executed outcome passed;
* ``stable_fail`` -- every executed outcome failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e.
  the test was green and is now red;
* ``flaky`` -- any other mix of passes and failures.

Skipped outcomes count towards ``skipped`` but not towards the pass rate.
Tests that were skipped in every run have no executed outcome to classify and
are listed separately in :attr:`FlakinessReport.skipped_only`.

Pass rates are exact :class:`fractions.Fraction` values.  The duration p95 uses
the nearest-rank method over the durations of executed outcomes.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing, and the
parser aborts at any DOCTYPE in other encodings (e.g. UTF-16), so no entity is
ever defined or expanded.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_STATUS_SEVERITY = {PASSED: 0, SKIPPED: 1, FAILED: 2}
_FORBIDDEN_DECL_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_NEWLY_REGRESSED_RE = re.compile(r"\AP+F+\Z")


class UnsafeXMLError(ValueError):
    """Raised when a report contains a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    @property
    def flip_rate(self) -> Fraction:
        """Pass/fail transitions per opportunity between executed runs."""
        executed = self.passes + self.failures
        if executed < 2:
            return Fraction(0)
        return Fraction(self.flips, executed - 1)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of this result."""
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "flip_rate": str(self.flip_rate),
            "flips": self.flips,
            "outcomes": list(self.outcomes),
            "pass_rate": str(self.pass_rate),
            "passes": self.passes,
            "skipped": self.skipped,
            "test_id": self.test_id,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results for a sequence of runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


class _DoctypeRejectingBuilder(ET.TreeBuilder):
    """Tree builder that aborts parsing at any DOCTYPE the byte scan missed.

    The byte scan cannot see declarations in non-ASCII-compatible encodings
    such as UTF-16, so the parser itself must refuse them as well.
    """

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML report into per-test results sorted by test id.

    The test id is ``classname.name`` (or ``name`` without a classname).  When
    a test appears more than once in a report, the most severe status wins
    (failed over skipped over passed) and durations are summed.

    Raises :class:`UnsafeXMLError` for DOCTYPE/ENTITY declarations and
    :class:`ValueError` for malformed XML or an unexpected root element.
    """
    raw = document.encode("utf-8") if isinstance(document, str) else document
    if _FORBIDDEN_DECL_RE.search(raw):
        raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")
    parser = ET.XMLParser(target=_DoctypeRejectingBuilder())
    try:
        parser.feed(raw)
        root = parser.close()
    except ET.ParseError as exc:
        raise ValueError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise ValueError(f"unexpected JUnit root element: {root.tag!r}")

    merged: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_case(case)
        previous = merged.get(result.test_id)
        if previous is not None:
            status = max(previous.status, result.status, key=_STATUS_SEVERITY.__getitem__)
            result = CaseResult(result.test_id, status, previous.duration + result.duration)
        merged[result.test_id] = result
    return [merged[test_id] for test_id in sorted(merged)]


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}.{name}" if classname else name
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(test_id, status, _parse_duration(case.get("time")))


def _parse_duration(value: str | None) -> float:
    try:
        duration = float(value) if value is not None else 0.0
    except ValueError:
        return 0.0
    return duration if math.isfinite(duration) and duration >= 0 else 0.0


def classify(outcomes: Sequence[str]) -> str:
    """Classify a test from its executed outcomes (``passed``/``failed``)."""
    if not outcomes:
        raise ValueError("cannot classify a test without executed outcomes")
    pattern = "".join("P" if outcome == PASSED else "F" for outcome in outcomes)
    if "F" not in pattern:
        return STABLE_PASS
    if "P" not in pattern:
        return STABLE_FAIL
    if _NEWLY_REGRESSED_RE.match(pattern):
        return NEWLY_REGRESSED
    return FLAKY


def duration_p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile, or ``0.0`` when empty."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[rank - 1]


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report.

    Tests are ranked by flip rate, then flip count, then failure count (all
    descending), with the test id as the final tie-breaker.
    """
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id in sorted(history):
        results = history[test_id]
        executed = [result for result in results if result.status != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        outcomes = tuple(result.status for result in executed)
        passes = outcomes.count(PASSED)
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=classify(outcomes),
                outcomes=tuple(result.status for result in results),
                passes=passes,
                failures=len(outcomes) - passes,
                skipped=len(results) - len(executed),
                flips=sum(a != b for a, b in zip(outcomes, outcomes[1:])),
                pass_rate=Fraction(passes, len(outcomes)),
                duration_p95=duration_p95([result.duration for result in executed]),
            )
        )
    tests.sort(key=lambda t: (-t.flip_rate, -t.flips, -t.failures, t.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def analyze_reports(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents (oldest run first) and aggregate them."""
    return aggregate_runs([parse_junit_xml(document) for document in documents])


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in rank order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | Skipped | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(test.test_id)} | {test.classification} "
            f"| {test.pass_rate} | {test.failures} | {test.flips} "
            f"| {test.skipped} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- {_escape_cell(test_id)}" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
