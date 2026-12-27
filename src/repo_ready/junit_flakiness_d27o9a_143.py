"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree` into a mapping of
test identifier to :class:`CaseResult`.  Documents containing a ``<!DOCTYPE``
or ``<!ENTITY`` declaration anywhere are rejected before parsing, so entities
are never defined or expanded.

:func:`classify_runs` aggregates the per-run results, oldest run first.  Only
executed outcomes (passed or failed) count; a test that is skipped or absent in
a run contributes nothing for that run.  Over the executed outcomes a test is

* ``stable_pass`` when every run passed,
* ``stable_fail`` when every run failed,
* ``newly_regressed`` when one or more passes are followed only by failures,
* ``flaky`` for any other mix (including a failure that later passed).

Tests never executed in any run are listed separately as ``skipped_only``.
Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs.  Tests are ranked by outcome
flips, then failure count (both descending), then identifier.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test appears several times in one run (e.g. reruns), the worst wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome and duration in seconds of one test case in one run."""

    status: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": round(self.duration_p95, 6),
            "failed": self.failed,
            "flips": self.flips,
            "id": self.identifier,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "passed": self.passed,
            "skipped": self.skipped,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus never-executed test identifiers."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        counts = {name: 0 for name in CLASSIFICATIONS}
        for stats in self.tests:
            counts[stats.classification] += 1
        return {
            "run_count": self.run_count,
            "skipped_only": list(self.skipped_only),
            "summary": counts,
            "tests": [stats.to_dict() for stats in self.tests],
        }


def parse_junit_xml(document: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into ``{identifier: CaseResult}``.

    The root must be ``<testsuites>`` or ``<testsuite>``.  Identifiers are
    ``classname.name`` (or ``name`` without a classname).
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit report is not valid UTF-8") from exc
    if _FORBIDDEN_DECL_RE.search(document):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document.lstrip("\ufeff"))
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        identifier = _case_identifier(case)
        result = CaseResult(_case_status(case), _case_duration(case, identifier))
        previous = results.get(identifier)
        if previous is not None:
            result = CaseResult(
                max(previous.status, result.status, key=_SEVERITY.__getitem__),
                max(previous.duration, result.duration),
            )
        results[identifier] = result
    return results


def classify_runs(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report."""
    identifiers = sorted({identifier for run in runs for identifier in run})
    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for identifier in identifiers:
        executed = [
            run[identifier]
            for run in runs
            if identifier in run and run[identifier].status != SKIPPED
        ]
        if not executed:
            skipped_only.append(identifier)
            continue
        tests.append(_aggregate(identifier, executed, len(runs)))
    tests.sort(key=lambda s: (-s.flips, -s.failed, s.identifier))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def analyze_reports(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents (oldest first) and classify the results."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed "
        "| Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(stats.identifier)} | "
            f"{stats.classification} | {float(stats.pass_rate) * 100:.2f}% | "
            f"{stats.passed} | {stats.failed} | {stats.skipped} | "
            f"{stats.flips} | {stats.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("")
        lines.append("_No executed tests._")
    if report.skipped_only:
        lines.append("")
        names = ", ".join(f"`{identifier}`" for identifier in report.skipped_only)
        lines.append(f"Never executed: {names}")
    return "\n".join(lines) + "\n"


def _aggregate(
    identifier: str, executed: list[CaseResult], run_count: int
) -> TestStats:
    statuses = [result.status for result in executed]
    passed = statuses.count(PASSED)
    failed = len(statuses) - passed
    flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    return TestStats(
        identifier=identifier,
        classification=_classify(statuses, flips),
        passed=passed,
        failed=failed,
        skipped=run_count - len(executed),
        flips=flips,
        pass_rate=Fraction(passed, len(statuses)),
        duration_p95=_p95([result.duration for result in executed]),
    )


def _classify(statuses: list[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if statuses[0] == PASSED else STABLE_FAIL
    if flips == 1 and statuses[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _case_identifier(case: ET.Element) -> str:
    name = (case.get("name") or "").strip()
    if not name:
        raise JUnitParseError("<testcase> is missing a name")
    classname = (case.get("classname") or "").strip()
    return f"{classname}.{name}" if classname else name


def _case_status(case: ET.Element) -> str:
    tags = {child.tag for child in case}
    if tags & _FAILURE_TAGS:
        return FAILED
    if "skipped" in tags:
        return SKIPPED
    return PASSED


def _case_duration(case: ET.Element, identifier: str) -> float:
    raw = case.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise JUnitParseError(f"invalid time for {identifier!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time for {identifier!r}")
    return duration


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
