"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML document (a ``<testsuites>`` or a
single ``<testsuite>`` root) into per-test results using
:mod:`xml.etree.ElementTree`.  Documents containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration anywhere are rejected before parsing, so no entity is
ever defined or expanded.

``classify_runs`` aggregates results from runs ordered oldest first.  Skipped
outcomes are counted but ignored for classification; the executed outcomes
decide the category:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: passed in every earlier run, then failed from some run
  through the latest one;
- ``flaky``: any other mix of passes and failures, including recoveries;
- ``skipped``: never executed, so it cannot be judged.

Reports are ranked by flakiness (number of pass/fail flips between consecutive
executed runs), then failure count, then test id, and rendered as sorted JSON
or a Markdown triage table.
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
NEVER_RUN = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
# Within one run a duplicated test id keeps its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class UnsafeXMLError(ValueError):
    """Raised when a report contains a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class TestCaseResult:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    category: str
    passed: int
    failed: int
    skipped: int
    flips: int
    duration_p95: float | None

    @property
    def executed(self) -> int:
        """Number of runs where the test passed or failed."""
        return self.passed + self.failed

    @property
    def pass_rate(self) -> Fraction | None:
        """Exact share of executed runs that passed, or ``None`` if never run."""
        if not self.executed:
            return None
        return Fraction(self.passed, self.executed)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of the report."""
        rate = self.pass_rate
        return {
            "category": self.category,
            "duration_p95": None if self.duration_p95 is None else round(self.duration_p95, 3),
            "failed": self.failed,
            "flips": self.flips,
            "pass_rate": None if rate is None else f"{rate.numerator}/{rate.denominator}",
            "passed": self.passed,
            "skipped": self.skipped,
            "test_id": self.test_id,
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing means zero, garbage is an error."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("JUnit testcase has a non-numeric time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("JUnit testcase time must be a finite, non-negative number")
    return value


def _testcase_result(testcase: ET.Element) -> TestCaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif child_tags & _SKIPPED_TAGS:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestCaseResult(test_id, outcome, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[TestCaseResult, ...]:
    """Parse one JUnit XML report into results sorted by test id.

    The root must be ``<testsuites>`` or ``<testsuite>``; suites without test
    cases yield an empty tuple.  When a test id appears more than once (for
    example after in-run retries) the worst outcome and longest duration win.

    Raises:
        UnsafeXMLError: if the document declares a DOCTYPE or ENTITY.
        ValueError: if the document is empty, malformed, has an unexpected
            root element or an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise UnsafeXMLError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text.strip())
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in {"testsuites", "testsuite"}:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    merged: dict[str, TestCaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _testcase_result(element)
        previous = merged.get(result.test_id)
        if previous is not None:
            worst = max(previous.outcome, result.outcome, key=_OUTCOME_SEVERITY.__getitem__)
            result = TestCaseResult(
                result.test_id, worst, max(previous.duration, result.duration)
            )
        merged[result.test_id] = result
    return tuple(merged[test_id] for test_id in sorted(merged))


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _categorize(executed: Sequence[str]) -> str:
    """Pick a category from executed outcomes ordered oldest first."""
    if not executed:
        return NEVER_RUN
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(outcome == FAILED for outcome in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _ranking_key(report: TestFlakiness) -> tuple[int, int, str]:
    return (-report.flips, -report.failed, report.test_id)


def classify_runs(
    runs: Sequence[Iterable[TestCaseResult]],
) -> tuple[TestFlakiness, ...]:
    """Aggregate per-run results, ordered oldest first, into ranked reports.

    A test missing from a run simply has no outcome for it.  ``duration_p95``
    uses the nearest-rank method over executed runs only.
    """
    history: dict[str, list[TestCaseResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.test_id, []).append(result)

    reports = []
    for test_id, results in history.items():
        executed = [r for r in results if r.outcome != SKIPPED]
        outcomes = [r.outcome for r in executed]
        reports.append(
            TestFlakiness(
                test_id=test_id,
                category=_categorize(outcomes),
                passed=outcomes.count(PASSED),
                failed=outcomes.count(FAILED),
                skipped=len(results) - len(executed),
                flips=sum(a != b for a, b in zip(outcomes, outcomes[1:])),
                duration_p95=_p95([r.duration for r in executed]),
            )
        )
    return tuple(sorted(reports, key=_ranking_key))


def analyze_junit_runs(xml_texts: Sequence[str]) -> tuple[TestFlakiness, ...]:
    """Parse JUnit XML reports ordered oldest first and classify their tests."""
    return classify_runs([parse_junit_run(text) for text in xml_texts])


def render_json(reports: Sequence[TestFlakiness]) -> str:
    """Render reports as deterministic JSON with sorted keys, in ranked order."""
    ranked = sorted(reports, key=_ranking_key)
    summary = {
        category: sum(report.category == category for report in ranked)
        for category in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, NEVER_RUN)
    }
    payload = {"summary": summary, "tests": [report.to_dict() for report in ranked]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(reports: Sequence[TestFlakiness]) -> str:
    """Render reports as a Markdown triage table in ranked order."""
    lines = [
        "| Rank | Test | Category | Pass rate | Passed | Failed | Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, report in enumerate(sorted(reports, key=_ranking_key), start=1):
        rate = report.pass_rate
        rate_text = "n/a" if rate is None else f"{float(rate) * 100:.2f}%"
        p95_text = "n/a" if report.duration_p95 is None else f"{report.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(report.test_id)} | {report.category} | {rate_text} "
            f"| {report.passed} | {report.failed} | {report.skipped} | {report.flips} "
            f"| {p95_text} |"
        )
    return "\n".join(lines) + "\n"
