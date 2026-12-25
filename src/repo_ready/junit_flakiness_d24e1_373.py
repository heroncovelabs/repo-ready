"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a single
``<testsuite>`` root), supplied oldest first.  Documents are parsed with
:mod:`xml.etree.ElementTree`; any ``<!DOCTYPE`` or ``<!ENTITY`` markup
anywhere in the text is rejected before parsing, so no entity is ever
defined or expanded.  The check is deliberately fail-closed: such markup is
refused even where it would be harmless, e.g. inside a comment or CDATA.

Per test, only executed (passed or failed) outcomes count; skipped runs and
runs in which the test is absent are ignored.  Over the executed outcomes in
run order a test is:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that is still failing in the latest run;
* ``flaky`` -- any other mix of passes and failures;
* ``skipped`` -- never executed (skipped or absent in every run).

The pass rate is an exact :class:`~fractions.Fraction` of passes over
executions and the duration p95 uses the nearest-rank method over executed
durations, kept as :class:`~decimal.Decimal`.  Reports are ranked by flip
count (status changes between consecutive executions), then failure count,
then identifier, so output is deterministic for the same input.
"""

from __future__ import annotations

import json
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
NEVER_EXECUTED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_FORBIDDEN_MARKUP_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_STATUS_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    identifier: str
    status: str
    duration: Decimal


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs.

    ``history`` holds one entry per run, oldest first: the status in that run
    or ``None`` when the test did not appear in it.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str | None, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction | None
    duration_p95: Decimal | None

    @property
    def executions(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures


@dataclass(frozen=True)
class FlakinessReport:
    """Per-test flakiness for a sequence of runs, ranked for triage."""

    run_count: int
    tests: tuple[TestFlakiness, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> Decimal:
    """Parse a ``time`` attribute in seconds; a missing value means zero."""
    if raw is None or not raw.strip():
        return Decimal(0)
    try:
        value = Decimal(raw.strip())
    except InvalidOperation:
        raise ValueError("JUnit testcase has a non-numeric time") from None
    if not value.is_finite() or value < 0:
        raise ValueError("JUnit testcase time must be a finite, non-negative number")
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


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in report order.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the text contains DOCTYPE or ENTITY markup, is not
            well-formed XML, has a root other than ``<testsuites>`` or
            ``<testsuite>``, or carries an invalid ``time``.  Messages never
            include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if _FORBIDDEN_MARKUP_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY markup is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_duplicate(first: CaseResult, second: CaseResult) -> CaseResult:
    """Combine repeated cases within one run: failure wins, then pass."""
    precedence = (SKIPPED, PASSED, FAILED)
    status = max(first.status, second.status, key=precedence.index)
    return CaseResult(first.identifier, status, max(first.duration, second.duration))


def _p95(durations: Sequence[Decimal]) -> Decimal | None:
    """Nearest-rank 95th percentile, or ``None`` for no samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a test from its executed statuses in run order."""
    if not executed:
        return NEVER_EXECUTED
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _summarize_test(
    identifier: str, results: Sequence[CaseResult | None]
) -> TestFlakiness:
    """Aggregate one test's per-run results (``None`` where absent)."""
    history = tuple(result.status if result else None for result in results)
    executed = [r for r in results if r is not None and r.status != SKIPPED]
    statuses = [r.status for r in executed]
    passes = statuses.count(PASSED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(statuses),
        history=history,
        passes=passes,
        failures=statuses.count(FAILED),
        skips=history.count(SKIPPED),
        flips=sum(1 for a, b in zip(statuses, statuses[1:]) if a != b),
        pass_rate=Fraction(passes, len(statuses)) if statuses else None,
        duration_p95=_p95([r.duration for r in executed]),
    )


def analyze_runs(runs: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest first) and classify every test.

    Raises:
        TypeError, ValueError: as :func:`parse_junit_run`, for any run.
    """
    per_run: list[dict[str, CaseResult]] = []
    for xml_text in runs:
        cases: dict[str, CaseResult] = {}
        for case in parse_junit_run(xml_text):
            previous = cases.get(case.identifier)
            cases[case.identifier] = (
                case if previous is None else _merge_duplicate(previous, case)
            )
        per_run.append(cases)

    identifiers = sorted({name for cases in per_run for name in cases})
    tests = [
        _summarize_test(name, [cases.get(name) for cases in per_run])
        for name in identifiers
    ]
    tests.sort(key=lambda t: (-t.flips, -t.failures, t.identifier))
    return FlakinessReport(run_count=len(per_run), tests=tuple(tests))


def _test_to_dict(test: TestFlakiness) -> dict[str, object]:
    return {
        "identifier": test.identifier,
        "classification": test.classification,
        "history": list(test.history),
        "passes": test.passes,
        "failures": test.failures,
        "skips": test.skips,
        "executions": test.executions,
        "flips": test.flips,
        "pass_rate": None if test.pass_rate is None else str(test.pass_rate),
        "duration_p95_s": None if test.duration_p95 is None else str(test.duration_p95),
    }


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON (sorted keys, ranked tests).

    ``pass_rate`` is an exact fraction string such as ``"2/3"`` and
    ``duration_p95_s`` the decimal string from the reports.
    """
    payload = {
        "run_count": report.run_count,
        "tests": [_test_to_dict(test) for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table.

    History uses ``P``/``F``/``S`` for passed/failed/skipped and ``-`` for a
    run in which the test was absent, oldest run first.
    """
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Test | Classification | History | Pass rate | Failures | Flips | p95 (s) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for test in report.tests:
        history = "".join(_STATUS_SYMBOLS[status] for status in test.history)
        pass_rate = (
            "n/a"
            if test.pass_rate is None
            else f"{test.passes}/{test.executions} ({float(test.pass_rate):.2%})"
        )
        p95 = "n/a" if test.duration_p95 is None else str(test.duration_p95)
        lines.append(
            f"| {_escape_cell(test.identifier)} | {test.classification} "
            f"| {history} | {pass_rate} | {test.failures} | {test.flips} | {p95} |"
        )
    if not report.tests:
        lines.append("| _no tests_ | | | | | | |")
    return "\n".join(lines) + "\n"
