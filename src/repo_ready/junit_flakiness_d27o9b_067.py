"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

Outcomes are then aggregated per test across the runs, in the order given:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Skipped runs (and runs in which the test is absent) are ignored; tests that
were never executed are listed separately as ``skipped_only``.  Pass rates are
computed as exact :class:`fractions.Fraction` values and the duration p95 uses
the nearest-rank method over :class:`decimal.Decimal` durations.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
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
# Worst outcome wins when a test appears more than once in a single run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case within a single run."""

    identifier: str
    status: str
    duration: Decimal | None


@dataclass(frozen=True)
class RunReport:
    """All test case outcomes of one CI run, keyed by test identifier."""

    run_id: str
    cases: dict[str, CaseResult]


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome of one test across the ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: Decimal | None
    history: tuple[str, ...]


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classifications for every executed test plus never-run tests."""

    run_ids: tuple[str, ...]
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> Decimal | None:
    """Parse a ``time`` attribute; missing, invalid or negative values are ``None``."""
    if raw is None:
        return None
    try:
        value = Decimal(raw.strip())
    except InvalidOperation:
        return None
    if not value.is_finite() or value < 0:
        return None
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def _merge(existing: CaseResult, new: CaseResult) -> CaseResult:
    """Combine repeated results of one test in the same run (worst status, max time)."""
    status = max(existing.status, new.status, key=_SEVERITY.__getitem__)
    durations = [d for d in (existing.duration, new.duration) if d is not None]
    return CaseResult(existing.identifier, status, max(durations, default=None))


def parse_junit_run(xml_text: str, run_id: str) -> RunReport:
    """Parse one JUnit XML report into a :class:`RunReport`.

    The root element must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and XML namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with ``<skipped>`` was
    skipped, and any other case passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE/ENTITY declaration, is
            not well-formed, or has an unexpected root element.  The message
            never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    cases: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _case_result(element)
        previous = cases.get(result.identifier)
        cases[result.identifier] = result if previous is None else _merge(previous, result)
    return RunReport(run_id=run_id, cases=cases)


def _p95(durations: Sequence[Decimal]) -> Decimal | None:
    """Return the nearest-rank 95th percentile, or ``None`` with no samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(len(ordered) * 0.95) - 1]


def _classify_history(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of pass/fail outcomes in run order."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(test: TestFlakiness) -> tuple[int, int, str]:
    return (-test.flips, -test.failed, test.identifier)


def classify_runs(runs: Sequence[RunReport]) -> FlakinessReport:
    """Aggregate ordered runs (oldest first) into a ranked :class:`FlakinessReport`.

    Tests are ranked by flakiness (number of pass/fail flips between
    consecutive executed runs, descending), then failure count (descending),
    then identifier.
    """
    identifiers = sorted({name for run in runs for name in run.cases})
    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in identifiers:
        results = [run.cases[identifier] for run in runs if identifier in run.cases]
        history = tuple(result.status for result in results)
        executed = [status for status in history if status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        passed = executed.count(PASSED)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify_history(executed),
                passed=passed,
                failed=executed.count(FAILED),
                skipped=len(history) - len(executed),
                flips=sum(1 for a, b in zip(executed, executed[1:]) if a != b),
                pass_rate=Fraction(passed, len(executed)),
                duration_p95=_p95(
                    [
                        result.duration
                        for result in results
                        if result.status != SKIPPED and result.duration is not None
                    ]
                ),
                history=history,
            )
        )
    return FlakinessReport(
        run_ids=tuple(run.run_id for run in runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        skipped_only=tuple(skipped_only),
    )


def _format_p95(value: Decimal | None) -> str | None:
    return None if value is None else f"{value:.3f}"


def to_json(report: FlakinessReport) -> str:
    """Serialize ``report`` as deterministic JSON (sorted keys, ranked tests).

    ``pass_rate`` is the exact fraction as ``"passed/executed"`` alongside a
    ``pass_rate_pct`` rounded to two decimals; ``duration_p95_s`` is a string
    with three decimals, or ``null`` when no duration was recorded.
    """
    counts = {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0}
    for test in report.tests:
        counts[test.classification] += 1
    payload = {
        "runs": list(report.run_ids),
        "summary": counts,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "id": test.identifier,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "flips": test.flips,
                "pass_rate": f"{test.pass_rate.numerator}/{test.pass_rate.denominator}",
                "pass_rate_pct": round(float(test.pass_rate * 100), 2),
                "duration_p95_s": _format_p95(test.duration_p95),
                "history": list(test.history),
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in rank order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Flips | Failures | Skipped | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        executed = test.passed + test.failed
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
            f"| {test.passed}/{executed} ({float(test.pass_rate * 100):.2f}%) "
            f"| {test.flips} | {test.failed} | {test.skipped} "
            f"| {_format_p95(test.duration_p95) or '-'} |"
        )
    if report.skipped_only:
        lines.append("")
        lines.append("Never executed (skipped in every run):")
        lines.extend(f"- {_escape_cell(name)}" for name in report.skipped_only)
    return "\n".join(lines) + "\n"
