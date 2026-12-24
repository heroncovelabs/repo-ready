"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each CI run is one JUnit XML document.  :func:`parse_junit_xml` turns a
document into per-case results, :func:`classify_runs` aggregates the results
of runs given oldest first, and :func:`render_json` / :func:`render_markdown`
emit deterministic triage tables.

Parsing uses :mod:`xml.etree.ElementTree` and fails closed: any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere is rejected
before parsing, so no entity is ever defined or expanded.  Failure messages
and captured output are dropped so secrets printed by tests never reach the
report or error messages.

Per test, the outcome of each run is ``failed`` if any occurrence of the case
in that run failed or errored, otherwise ``passed`` if any occurrence ran,
otherwise ``skipped``.  Skipped runs and runs where the test is absent are
ignored for classification.  Over the remaining (executed) runs, in order:

* ``stable_pass``: every executed run passed;
* ``stable_fail``: every executed run failed;
* ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that persists through the latest run;
* ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run they appear in are not classified; they
are listed separately as ``skipped_only``.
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
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class TestResult:
    """One ``<testcase>`` occurrence in a single run.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` if absent.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float | None
    outcomes: tuple[str, ...]

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests in triage order plus never-executed tests."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute; reject negative or non-finite values."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _test_result(testcase: ET.Element) -> TestResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return TestResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML run into its test case results in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; XML namespaces are
    ignored.  An empty suite yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root, or carries an invalid
            ``time`` attribute.  The message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _test_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_outcome(statuses: Iterable[str]) -> str:
    """Collapse the occurrences of one test within a single run."""
    seen = set(statuses)
    if FAILED in seen:
        return FAILED
    if PASSED in seen:
        return PASSED
    return SKIPPED


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` without durations."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify the ordered pass/fail outcomes of the executed runs."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(
    identifier: str, outcomes: Sequence[str], durations: Sequence[float]
) -> TestFlakiness:
    """Build the :class:`TestFlakiness` record for one executed test."""
    executed = [outcome for outcome in outcomes if outcome != SKIPPED]
    passed = executed.count(PASSED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed),
        passed=passed,
        failed=len(executed) - passed,
        skipped=len(outcomes) - len(executed),
        transitions=sum(1 for a, b in zip(executed, executed[1:]) if a != b),
        pass_rate=Fraction(passed, len(executed)),
        duration_p95=_p95(durations),
        outcomes=tuple(outcomes),
    )


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate per-run results, given oldest run first, into a report.

    ``outcomes`` on each record lists the collapsed outcome of every run the
    test appears in, in run order.  The p95 duration is taken over all
    non-skipped occurrences that report a time.  Tests are ranked by
    transitions between pass and fail (descending), then failure count
    (descending), then identifier.
    """
    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in runs:
        statuses: dict[str, list[str]] = {}
        for result in run:
            statuses.setdefault(result.identifier, []).append(result.status)
            if result.status != SKIPPED and result.duration is not None:
                durations.setdefault(result.identifier, []).append(result.duration)
        for identifier, run_statuses in statuses.items():
            outcomes.setdefault(identifier, []).append(_run_outcome(run_statuses))

    tests = [
        _aggregate(identifier, test_outcomes, durations.get(identifier, ()))
        for identifier, test_outcomes in outcomes.items()
        if any(outcome != SKIPPED for outcome in test_outcomes)
    ]
    tests.sort(key=lambda test: (-test.transitions, -test.failed, test.identifier))
    skipped_only = sorted(
        identifier
        for identifier, test_outcomes in outcomes.items()
        if all(outcome == SKIPPED for outcome in test_outcomes)
    )
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def analyze_junit_runs(xml_documents: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML documents, oldest run first, and classify the tests."""
    return classify_runs([parse_junit_xml(document) for document in xml_documents])


def _summary(report: FlakinessReport) -> dict[str, int]:
    """Count classified tests per classification."""
    counts = dict.fromkeys(CLASSIFICATIONS, 0)
    for test in report.tests:
        counts[test.classification] += 1
    return counts


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys.

    ``pass_rate`` is the exact fraction as a ``"passed/executed"`` string.
    """
    payload = {
        "run_count": report.run_count,
        "summary": _summary(report),
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "transitions": test.transitions,
                "pass_rate": f"{test.passed}/{test.executed}",
                "duration_p95": test.duration_p95,
                "outcomes": list(test.outcomes),
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    """Make text safe inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in rank order."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed "
        "| Skipped | Transitions | p95 duration (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
            f"| {test.passed}/{test.executed} | {test.passed} | {test.failed} "
            f"| {test.skipped} | {test.transitions} | {p95} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- {_escape_cell(name)}" for name in report.skipped_only)
    return "\n".join(lines) + "\n"
