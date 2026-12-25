"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
mentions ``<!DOCTYPE`` or ``<!ENTITY`` (anywhere, case-insensitively) is
rejected before parsing, so entities are never defined or expanded.

Runs are aggregated oldest first.  Skipped and absent cases do not count as
executions; the executed outcomes of each test decide its classification:

* ``stable_pass``: every execution passed.
* ``stable_fail``: every execution failed.
* ``newly_regressed``: one or more passes followed only by failures.
* ``flaky``: any other mix of passes and failures.

Tests that were never executed are listed separately as skipped-only.
Pass rates are exact :class:`~fractions.Fraction` values and durations are
exact :class:`~decimal.Decimal` values, so rankings and reports are fully
deterministic.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
MISSING = "missing"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# Higher wins when a test case appears more than once in a single run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", MISSING: "-"}


@dataclass(frozen=True)
class CaseRun:
    """The outcome of one test case in one run.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` if absent.
    """

    status: str
    duration: Decimal | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one executed test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: Decimal | None


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every test seen in the runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> Decimal | None:
    """Parse a ``time`` attribute as non-negative seconds."""
    if raw is None or not raw.strip():
        return None
    try:
        value = Decimal(raw.strip())
    except InvalidOperation:
        raise ValueError("invalid testcase time attribute") from None
    if not value.is_finite() or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _case_status(testcase: ET.Element) -> str:
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if SKIPPED in child_tags:
        return SKIPPED
    return PASSED


def _merge(previous: CaseRun | None, current: CaseRun) -> CaseRun:
    """Combine repeated cases of one run: worst status wins, times add up."""
    if previous is None:
        return current
    status = max(previous.status, current.status, key=_SEVERITY.__getitem__)
    if previous.duration is None or current.duration is None:
        duration = previous.duration if current.duration is None else current.duration
    else:
        duration = previous.duration + current.duration
    return CaseRun(status=status, duration=duration)


def parse_junit_xml(xml_text: str) -> dict[str, CaseRun]:
    """Parse one JUnit XML report into ``{test_id: CaseRun}``.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and XML namespaces are ignored.  The test id
    is ``classname.name`` (or just ``name``).  A case with a ``<failure>`` or
    ``<error>`` child failed, one with ``<skipped>`` was skipped, and any
    other case passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root or an invalid ``time``.
            Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    cases: dict[str, CaseRun] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"
        current = CaseRun(_case_status(element), _parse_duration(element.get("time")))
        cases[test_id] = _merge(cases.get(test_id), current)
    return cases


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[Decimal]) -> Decimal | None:
    """Nearest-rank 95th percentile."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n)
    return ordered[rank - 1]


def classify_runs(runs: Sequence[Mapping[str, CaseRun]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report.

    Flakiness is the share of consecutive executions whose outcome flipped
    between pass and fail.  Tests are ranked by flakiness, then failure
    count (both descending), then test id.
    """
    test_ids = sorted({test_id for run in runs for test_id in run})
    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in runs]
        history = tuple(MISSING if result is None else result.status for result in results)
        executed = [status for status in history if status in (PASSED, FAILED)]
        if not executed:
            skipped_only.append(test_id)
            continue
        flips = sum(1 for before, after in zip(executed, executed[1:]) if before != after)
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(executed),
                history=history,
                passes=executed.count(PASSED),
                failures=executed.count(FAILED),
                skips=history.count(SKIPPED),
                pass_rate=Fraction(executed.count(PASSED), len(executed)),
                flakiness=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
                duration_p95=_p95(
                    [
                        result.duration
                        for result in results
                        if result is not None
                        and result.status in (PASSED, FAILED)
                        and result.duration is not None
                    ]
                ),
            )
        )
    tests.sort(key=lambda test: (-test.flakiness, -test.failures, test.test_id))
    return FlakinessReport(
        run_count=len(runs), tests=tuple(tests), skipped_only=tuple(skipped_only)
    )


def analyze_junit_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest first) and classify their tests."""
    return classify_runs([parse_junit_xml(xml_text) for xml_text in xml_runs])


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serializable view of ``report``."""
    return {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "classification": test.classification,
                "duration_p95": None if test.duration_p95 is None else str(test.duration_p95),
                "failures": test.failures,
                "flakiness": _fraction_text(test.flakiness),
                "history": list(test.history),
                "pass_rate": _fraction_text(test.pass_rate),
                "passes": test.passes,
                "rank": rank,
                "skips": test.skips,
                "test_id": test.test_id,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in ranking order."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "n/a" if test.duration_p95 is None else str(test.duration_p95)
        history = "".join(_HISTORY_SYMBOLS[status] for status in test.history)
        lines.append(
            f"| {rank} | {_markdown_cell(test.test_id)} | {test.classification} "
            f"| {float(test.pass_rate):.2%} ({test.passes}/{test.passes + test.failures}) "
            f"| {test.failures} | {_fraction_text(test.flakiness)} | {p95} | `{history}` |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run: " + ", ".join(report.skipped_only)]
    return "\n".join(lines) + "\n"
