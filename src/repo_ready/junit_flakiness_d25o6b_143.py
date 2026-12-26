"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one JUnit XML document (a ``<testsuites>`` or
``<testsuite>`` root) into :class:`CaseResult` records in document order.
Parsing uses :mod:`xml.etree.ElementTree` and fails closed: any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration, or that cannot be
decoded as UTF-8, raises :class:`JUnitSecurityError` before or during parsing,
so no entity is ever defined or expanded.

``aggregate_runs`` combines the results of runs given oldest first.  Skipped
cases are counted but ignored for classification; the executed outcomes, in
run order, decide the classification:

- ``stable_pass``: every executed attempt passed;
- ``stable_fail``: every executed attempt failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run are listed separately in
:attr:`FlakinessReport.skipped_only`.  Pass rates and flip rates are exact
:class:`~fractions.Fraction` values; ``duration_p95`` uses the nearest-rank
method over executed attempts.

``render_json`` and ``render_markdown`` emit triage tables ranked by flip rate
(descending), then failure count (descending), then test id.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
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
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a document is not well-formed JUnit XML."""


class JUnitSecurityError(JUnitParseError):
    """Raised when a document carries DOCTYPE/ENTITY declarations."""


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome: ``status`` is passed, failed or skipped."""

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view; rates carry an exact string too."""
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": round(float(self.pass_rate), 4),
            "pass_rate_exact": _fraction_text(self.pass_rate),
            "flip_rate": round(float(self.flip_rate), 4),
            "flip_rate_exact": _fraction_text(self.flip_rate),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus tests that never executed."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of the report."""
        counts = {
            name: sum(1 for stats in self.tests if stats.classification == name)
            for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
        }
        return {
            "run_count": self.run_count,
            "summary": counts,
            "tests": [stats.to_dict() for stats in self.tests],
            "skipped_only": list(self.skipped_only),
        }


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that aborts parsing as soon as a DOCTYPE is seen."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise JUnitSecurityError("DOCTYPE declarations are not allowed")


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML document into case results in document order.

    A case with a ``<failure>`` or ``<error>`` child is failed, one with a
    ``<skipped>`` child is skipped, anything else passed.  The test id is
    ``classname::name`` (or ``name`` without a class).  Empty suites yield an
    empty list.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitSecurityError("JUnit XML must be UTF-8 encoded") from exc
    if not isinstance(document, str):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    if _FORBIDDEN_DECL_RE.search(document):
        raise JUnitSecurityError("DOCTYPE/ENTITY declarations are not allowed")

    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(document)
        root = parser.close()
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return [_case_result(case) for case in root.iter("testcase")]


def aggregate_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate case results of CI runs ordered oldest first."""
    statuses: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in runs:
        for case in run:
            statuses.setdefault(case.test_id, []).append(case.status)
            if case.status != SKIPPED:
                durations.setdefault(case.test_id, []).append(case.duration)

    tests = []
    skipped_only = []
    for test_id, history in statuses.items():
        executed = [status for status in history if status != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        passed = executed.count(PASSED)
        flips = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)
        tests.append(
            TestStats(
                test_id=test_id,
                classification=_classify(executed),
                passed=passed,
                failed=len(executed) - passed,
                skipped=len(history) - len(executed),
                pass_rate=Fraction(passed, len(executed)),
                flip_rate=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
                duration_p95=_p95(durations[test_id]),
            )
        )
    tests.sort(key=lambda stats: (-stats.flip_rate, -stats.failed, stats.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(sorted(skipped_only)))


def analyze_junit_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents of CI runs (oldest first) and aggregate them."""
    return aggregate_runs([parse_junit_xml(document) for document in documents])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Passed | Failed | Skipped | Pass rate | Flip rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(stats.test_id)}` | {stats.classification} "
            f"| {stats.passed} | {stats.failed} | {stats.skipped} "
            f"| {float(stats.pass_rate):.2%} | {float(stats.flip_rate):.2%} "
            f"| {stats.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"


def _case_result(case: ET.Element) -> CaseResult:
    name = case.get("name")
    if not name:
        raise JUnitParseError("<testcase> is missing a name attribute")
    classname = case.get("classname")
    test_id = f"{classname}::{name}" if classname else name

    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(test_id, status, duration)


def _classify(executed: list[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
