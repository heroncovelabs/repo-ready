"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before it
reaches the parser, so no internal or external entity is ever defined or
expanded.

Runs are aggregated oldest first.  Only executed (passed or failed) outcomes
count towards classification; skipped cases and runs in which a test is
absent are recorded in its history but otherwise ignored, and tests that
never executed are left out of the report.  An executed test is:

* ``stable_pass`` when every executed run passed;
* ``stable_fail`` when every executed run failed;
* ``newly_regressed`` when it passed at first and failed in every executed
  run since its first failure;
* ``flaky`` otherwise (it flipped between passing and failing more than once,
  or recovered after failing).

Pass rates are exact :class:`fractions.Fraction` values and ``duration_p95``
uses the nearest-rank method over executed runs, so it is always an observed
duration.  Reports rank tests by flip count, then failure count, then
identifier, making the JSON and Markdown output fully deterministic.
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

ABSENT = "-"
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S"}
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in a single run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float
    history: str

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {identifier!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time for test {identifier!r}")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    duration = _parse_duration(testcase.get("time"), identifier)
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into results keyed by test identifier.

    The identifier is ``classname.name`` (or just ``name``).  A case with a
    ``<failure>`` or ``<error>`` child failed, one with ``<skipped>`` was
    skipped, and any other case passed.  When an identifier repeats within a
    report, the most severe status (failed > passed > skipped) and the
    longest duration are kept.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document is empty, declares a DOCTYPE or ENTITY,
            is not well-formed, has a root other than ``<testsuites>`` or
            ``<testsuite>``, or carries an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not xml_text.strip():
        raise ValueError("JUnit XML report is empty")
    if _DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        case = _case_result(element)
        previous = results.get(case.identifier)
        if previous is not None:
            status = max(previous.status, case.status, key=_STATUS_SEVERITY.__getitem__)
            case = CaseResult(
                identifier=case.identifier,
                status=status,
                duration=max(previous.duration, case.duration),
            )
        results[case.identifier] = case
    return results


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``durations``."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a test from its executed statuses in run order."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, cases: Sequence[CaseResult | None]) -> TestFlakiness | None:
    """Aggregate one test's per-run results, or ``None`` if it never executed."""
    executed = [case for case in cases if case is not None and case.status != SKIPPED]
    if not executed:
        return None
    statuses = [case.status for case in executed]
    passed = statuses.count(PASSED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(statuses),
        passed=passed,
        failed=statuses.count(FAILED),
        skipped=sum(1 for case in cases if case is not None and case.status == SKIPPED),
        flips=sum(1 for before, after in zip(statuses, statuses[1:]) if before != after),
        pass_rate=Fraction(passed, len(statuses)),
        duration_p95=_p95([case.duration for case in executed]),
        history="".join(
            ABSENT if case is None else _HISTORY_SYMBOLS[case.status] for case in cases
        ),
    )


def classify_runs(reports: Sequence[str]) -> tuple[TestFlakiness, ...]:
    """Parse JUnit XML reports (oldest first) and classify every executed test.

    The result is ranked by flips (descending), failures (descending) and
    identifier, so the most flaky and most failing tests come first.

    Raises:
        TypeError, ValueError: as for :func:`parse_junit_run`.
    """
    runs = [parse_junit_run(report) for report in reports]
    identifiers = sorted({identifier for run in runs for identifier in run})
    aggregated = (
        _aggregate(identifier, [run.get(identifier) for run in runs])
        for identifier in identifiers
    )
    return tuple(
        sorted(
            (test for test in aggregated if test is not None),
            key=lambda test: (-test.flips, -test.failed, test.identifier),
        )
    )


def to_json(tests: Sequence[TestFlakiness]) -> str:
    """Render ranked results as deterministic JSON with sorted keys.

    ``pass_rate`` is the exact fraction as ``"passed/executed"``.
    """
    payload = [
        {
            "classification": test.classification,
            "duration_p95": test.duration_p95,
            "executed": test.executed,
            "failed": test.failed,
            "flips": test.flips,
            "history": test.history,
            "identifier": test.identifier,
            "pass_rate": f"{test.passed}/{test.executed}",
            "passed": test.passed,
            "rank": rank,
            "skipped": test.skipped,
        }
        for rank, test in enumerate(tests, start=1)
    ]
    return json.dumps({"tests": payload}, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(tests: Sequence[TestFlakiness]) -> str:
    """Render ranked results as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
            f"| {test.passed}/{test.executed} ({float(test.pass_rate):.1%}) "
            f"| {test.failed} | {test.flips} | {test.duration_p95:.3f} "
            f"| `{test.history}` |"
        )
    return "\n".join(lines) + "\n"
