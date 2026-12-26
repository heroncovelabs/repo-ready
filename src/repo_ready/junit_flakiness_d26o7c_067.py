"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed, even inside CDATA), so no entity is ever defined or
expanded.  Failure messages and captured output are dropped.

Outcomes are aggregated per test identifier across runs given oldest first.
Skipped executions are counted but ignored for classification, pass rates and
durations.  Using only the executed (passed/failed) outcomes in run order:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- executions passed, then failed from some run onward
  and never passed again (exactly one pass-to-fail transition);
* ``flaky`` -- any other mix of passes and failures.

Tests that were never executed (skipped in every run) cannot be classified
and are left out of the triage.  Pass rates are exact :class:`Fraction`
values and the duration p95 uses the nearest-rank method, so no
interpolation or float accumulation affects the result.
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in one report.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` if absent.
    """

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float | None
    history: str

    @property
    def executed(self) -> int:
        """Number of executions that passed or failed."""
        return self.passed + self.failed

    @property
    def flakiness(self) -> Fraction:
        """Share of consecutive executions whose outcome changed."""
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.transitions, self.executed - 1)


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for {identifier!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time attribute for {identifier!r}")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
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
    return CaseResult(
        identifier=identifier,
        status=status,
        duration=_parse_duration(testcase.get("time"), identifier),
    )


def parse_junit_xml(xml_text: str) -> list[CaseResult]:
    """Parse one JUnit XML report into case results in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; nested suites are
    walked recursively and namespaces are ignored.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document has a DOCTYPE/ENTITY declaration, is not
            well-formed, has another root element or an invalid ``time``.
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
    return [
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    ]


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` without samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str], transitions: int) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    if transitions == 1 and executed[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _summarize(identifier: str, results: Sequence[CaseResult]) -> TestFlakiness | None:
    executed = [result.status for result in results if result.status != SKIPPED]
    if not executed:
        return None
    transitions = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)
    passed = executed.count(PASSED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed, transitions),
        passed=passed,
        failed=len(executed) - passed,
        skipped=len(results) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passed, len(executed)),
        duration_p95=_p95(
            [
                result.duration
                for result in results
                if result.status != SKIPPED and result.duration is not None
            ]
        ),
        history="".join(result.status[0].upper() for result in results),
    )


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> list[TestFlakiness]:
    """Aggregate parsed runs (oldest first) into a ranked triage list.

    A test appearing several times in one run contributes each occurrence in
    document order.  Results are ranked by flakiness, then failure count
    (both descending), then identifier.
    """
    by_test: dict[str, list[CaseResult]] = {}
    for run in runs:
        for result in run:
            by_test.setdefault(result.identifier, []).append(result)
    summaries = [_summarize(identifier, results) for identifier, results in by_test.items()]
    return sorted(
        (summary for summary in summaries if summary is not None),
        key=lambda s: (-s.flakiness, -s.failed, s.identifier),
    )


def analyze_reports(xml_reports: Sequence[str]) -> list[TestFlakiness]:
    """Parse JUnit XML reports (oldest run first) and aggregate them."""
    return aggregate_runs([parse_junit_xml(text) for text in xml_reports])


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def to_json(results: Sequence[TestFlakiness]) -> str:
    """Render the triage as JSON with sorted keys, preserving ranking order."""
    tests = [
        {
            "classification": r.classification,
            "duration_p95": _round(r.duration_p95),
            "failed": r.failed,
            "flakiness": _round(float(r.flakiness)),
            "history": r.history,
            "identifier": r.identifier,
            "pass_rate": _round(float(r.pass_rate)),
            "pass_rate_fraction": f"{r.pass_rate.numerator}/{r.pass_rate.denominator}",
            "passed": r.passed,
            "skipped": r.skipped,
            "transitions": r.transitions,
        }
        for r in results
    ]
    return json.dumps({"tests": tests}, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(results: Sequence[TestFlakiness]) -> str:
    """Render the triage as a Markdown table in ranking order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failed | Skipped "
        "| Flakiness | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, r in enumerate(results, start=1):
        p95 = "-" if r.duration_p95 is None else f"{r.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(r.identifier)} | {r.classification} "
            f"| {float(r.pass_rate):.2%} ({r.passed}/{r.executed}) | {r.failed} "
            f"| {r.skipped} | {float(r.flakiness):.2f} | {p95} | {r.history} |"
        )
    return "\n".join(lines) + "\n"
