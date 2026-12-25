"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :func:`parse_junit_run` into per-case
results.  :func:`classify_runs` aggregates the results of runs given oldest
first and classifies every test that was executed at least once:

* ``stable_pass`` -- every executed attempt passed;
* ``stable_fail`` -- every executed attempt failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Skipped attempts and runs where a test is absent are kept in its history but
do not count towards the pass rate, flip count or duration percentile.  Tests
that were never executed are left out of the report.

The ranked results can be rendered as deterministic JSON
(:func:`render_json`) or as a Markdown triage table (:func:`render_markdown`).

Parsing is fail-closed: any document containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration is rejected before it reaches the XML parser, so no
entity is ever defined or expanded.  Failure messages and captured output are
dropped so secrets printed by tests never reach the report.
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
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", ABSENT: "-"}
# Within one run a failure outweighs a pass, which outweighs a skip.
_STATUS_PRIORITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in a single run.

    ``identifier`` is ``classname.name`` (or just ``name`` without a class),
    ``status`` one of :data:`PASSED`, :data:`FAILED` or :data:`SKIPPED`, and
    ``duration`` the ``time`` attribute in seconds (``0.0`` when missing).
    """

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs.

    ``history`` holds the test's status in each run, oldest first, using
    :data:`ABSENT` for runs that did not report it.  ``pass_rate`` is the
    exact fraction of executed (passed or failed) runs that passed, ``flips``
    the number of pass/fail changes between consecutive executed runs, and
    ``duration_p95`` the nearest-rank 95th percentile of executed durations.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flips: int
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute as a finite, non-negative number of seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("invalid testcase time attribute")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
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
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one run's JUnit XML report into case results in report order.

    The root element must be ``<testsuites>`` or ``<testsuite>``; every
    nested ``<testcase>`` is collected and XML namespaces are ignored.  A case
    with a ``<failure>`` or ``<error>`` child failed, one with a ``<skipped>``
    child was skipped, and any other case passed.  Empty suites yield an
    empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the text contains a DOCTYPE or ENTITY declaration, is
            not well-formed XML, has another root element, or carries an
            invalid ``time`` attribute.  Messages never include document
            content.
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

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(results: Iterable[CaseResult]) -> dict[str, CaseResult]:
    """Collapse repeated identifiers in one run into a single result.

    The most severe status wins and the longest duration is kept.
    """
    merged: dict[str, CaseResult] = {}
    for result in results:
        previous = merged.get(result.identifier)
        if previous is None:
            merged[result.identifier] = result
            continue
        status = max(previous.status, result.status, key=_STATUS_PRIORITY.__getitem__)
        merged[result.identifier] = CaseResult(
            result.identifier, status, max(previous.duration, result.duration)
        )
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``durations``."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of passed/failed statuses, oldest first."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _ranking_key(result: TestFlakiness) -> tuple[int, int, str]:
    """Most flips first, then most failures, then by identifier."""
    return (-result.flips, -result.failed, result.identifier)


def classify_runs(runs: Sequence[Iterable[CaseResult]]) -> tuple[TestFlakiness, ...]:
    """Aggregate case results of ordered runs (oldest first) per test.

    Returns one :class:`TestFlakiness` per test executed in at least one run,
    ranked by flip count, then failure count (both descending), then
    identifier.  A test reported several times in one run counts once for
    that run, with failure taking precedence over pass over skip.
    """
    merged_runs = [_merge_run(run) for run in runs]
    identifiers = sorted({identifier for run in merged_runs for identifier in run})

    results: list[TestFlakiness] = []
    for identifier in identifiers:
        attempts = [run.get(identifier) for run in merged_runs]
        history = tuple(ABSENT if case is None else case.status for case in attempts)
        executed = [
            case for case in attempts if case is not None and case.status != SKIPPED
        ]
        if not executed:
            continue
        statuses = [case.status for case in executed]
        passed = statuses.count(PASSED)
        results.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(statuses),
                history=history,
                passed=passed,
                failed=len(statuses) - passed,
                skipped=history.count(SKIPPED),
                pass_rate=Fraction(passed, len(statuses)),
                flips=sum(a != b for a, b in zip(statuses, statuses[1:])),
                duration_p95=_p95([case.duration for case in executed]),
            )
        )
    return tuple(sorted(results, key=_ranking_key))


def analyze_junit_runs(xml_texts: Sequence[str]) -> tuple[TestFlakiness, ...]:
    """Parse JUnit XML reports of ordered runs (oldest first) and classify them."""
    return classify_runs([parse_junit_run(text) for text in xml_texts])


def _history_symbols(result: TestFlakiness) -> str:
    """Return the run history as one character per run."""
    return "".join(_HISTORY_SYMBOLS[status] for status in result.history)


def render_json(results: Iterable[TestFlakiness]) -> str:
    """Render ranked results as deterministic, key-sorted JSON.

    ``pass_rate`` is the exact fraction as ``"passed/executed"`` and
    ``history`` uses one character per run: ``P`` passed, ``F`` failed,
    ``S`` skipped and ``-`` absent.
    """
    ranked = sorted(results, key=_ranking_key)
    tests = [
        {
            "rank": rank,
            "test": result.identifier,
            "classification": result.classification,
            "history": _history_symbols(result),
            "passed": result.passed,
            "failed": result.failed,
            "skipped": result.skipped,
            "executed": result.executed,
            "pass_rate": f"{result.pass_rate.numerator}/{result.pass_rate.denominator}",
            "flips": result.flips,
            "duration_p95": result.duration_p95,
        }
        for rank, result in enumerate(ranked, start=1)
    ]
    return json.dumps({"tests": tests}, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    """Escape text so it stays inside one Markdown table cell."""
    return " ".join(text.split()).replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(results: Iterable[TestFlakiness]) -> str:
    """Render ranked results as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | Skipped "
        "| p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, result in enumerate(sorted(results, key=_ranking_key), start=1):
        lines.append(
            f"| {rank} | {_markdown_cell(result.identifier)} "
            f"| {result.classification} "
            f"| {float(result.pass_rate):.1%} ({result.passed}/{result.executed}) "
            f"| {result.failed} | {result.flips} | {result.skipped} "
            f"| {result.duration_p95:.3f} | `{_history_symbols(result)}` |"
        )
    return "\n".join(lines) + "\n"
