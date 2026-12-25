"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Parsing is
fail-closed: any document containing a ``<!DOCTYPE`` or ``<!ENTITY``
declaration is rejected before it reaches the parser, so no entity is ever
defined or expanded.  Failure messages and captured output are dropped.

Runs are given oldest first.  For every test, the outcomes of the runs in
which it actually executed (skipped or absent runs are ignored) decide its
classification:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - one or more passes followed only by failures;
* ``flaky`` - any other mix of passes and failures.

Tests that never executed are listed separately as ``unexecuted_tests``.
Pass and flip rates are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method, so reports are reproducible.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome; ``duration`` is ``None`` when unreported."""

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str | None, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float | None

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    unexecuted_tests: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time is not a number") from None
    if not isfinite(value) or value < 0:
        raise ValueError("testcase time must be a finite, non-negative number")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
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
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in report order.

    The root must be ``<testsuites>`` or ``<testsuite>``; suites without test
    cases yield an empty tuple.  A case with a ``<failure>`` or ``<error>``
    child failed, one with a ``<skipped>`` child was skipped, any other passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the text declares a DOCTYPE or ENTITY, is not
            well-formed XML, has an unexpected root, or holds an invalid
            ``time``.  Messages never include document content.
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

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_status(statuses: list[str]) -> str:
    """Collapse repeated cases of one test in a run: any failure wins."""
    if FAILED in statuses:
        return FAILED
    if PASSED in statuses:
        return PASSED
    return SKIPPED


def _classify(executed: list[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _aggregate(
    identifier: str, runs: Sequence[Sequence[CaseResult]]
) -> TestFlakiness | None:
    """Aggregate one test, or return ``None`` if it never executed."""
    history: list[str | None] = []
    durations: list[float] = []
    for run in runs:
        cases = [case for case in run if case.identifier == identifier]
        if not cases:
            history.append(None)
            continue
        status = _merge_status([case.status for case in cases])
        history.append(status)
        if status != SKIPPED:
            durations.extend(
                case.duration
                for case in cases
                if case.status == status and case.duration is not None
            )

    executed = [status for status in history if status in (PASSED, FAILED)]
    if not executed:
        return None
    flips = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed),
        history=tuple(history),
        passed=executed.count(PASSED),
        failed=executed.count(FAILED),
        skipped=history.count(SKIPPED),
        pass_rate=Fraction(executed.count(PASSED), len(executed)),
        flip_rate=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_p95(durations),
    )


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked :class:`FlakinessReport`.

    Tests are ranked by flip rate, then failure count (both descending), then
    identifier, so the most unstable tests come first.
    """
    identifiers = sorted({case.identifier for run in runs for case in run})
    tests: list[TestFlakiness] = []
    unexecuted: list[str] = []
    for identifier in identifiers:
        test = _aggregate(identifier, runs)
        if test is None:
            unexecuted.append(identifier)
        else:
            tests.append(test)
    tests.sort(key=lambda test: (-test.flip_rate, -test.failed, test.identifier))
    return FlakinessReport(len(runs), tuple(tests), tuple(unexecuted))


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest first) and classify their tests."""
    return classify_runs([parse_junit_xml(text) for text in xml_texts])


def _history_code(history: tuple[str | None, ...]) -> str:
    return "".join(_HISTORY_CODES[status] for status in history)


def _ratio(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-ready view; rates are exact ``"num/den"`` strings."""
    return {
        "run_count": report.run_count,
        "tests": [
            {
                "classification": test.classification,
                "duration_p95": test.duration_p95,
                "failed": test.failed,
                "flip_rate": _ratio(test.flip_rate),
                "history": _history_code(test.history),
                "id": test.identifier,
                "pass_rate": _ratio(test.pass_rate),
                "passed": test.passed,
                "skipped": test.skipped,
            }
            for test in report.tests
        ],
        "unexecuted_tests": list(report.unexecuted_tests),
    }


def report_to_json(report: FlakinessReport) -> str:
    """Serialize the report as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as GitHub-flavoured Markdown.

    History codes per run, oldest first: ``P`` passed, ``F`` failed,
    ``S`` skipped, ``-`` absent.
    """
    lines = [
        "| Rank | Test | Classification | Pass rate | Flip rate | Failures | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {_ratio(test.pass_rate)} ({float(test.pass_rate):.2%}) "
            f"| {_ratio(test.flip_rate)} | {test.failed} | {p95} "
            f"| `{_history_code(test.history)}` |"
        )
    if report.unexecuted_tests:
        names = ", ".join(_md_cell(name) for name in report.unexecuted_tests)
        lines.extend(["", f"Never executed: {names}"])
    return "\n".join(lines) + "\n"
