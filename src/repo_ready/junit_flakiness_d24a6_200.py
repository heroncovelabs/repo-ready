"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is parsed with :mod:`xml.etree.ElementTree`.  Any document that
mentions a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no internal or external entities are ever defined or
expanded.  Failure messages and captured output are dropped.

Outcomes are aggregated per test identifier (``classname.name``) across the
runs, oldest first.  Skipped executions are counted but excluded from the pass
rate and the classification, which considers the executed (passed/failed)
outcomes in run order:

* ``stable_pass``: every execution passed.
* ``stable_fail``: every execution failed.
* ``newly_regressed``: one or more passes followed only by failures.
* ``flaky``: any other mix of passes and failures.
* ``skipped``: the test was never executed, so it cannot be classified.

Results are ranked by flakiness (pass/fail transitions), then failure count,
then identifier, and can be rendered as deterministic JSON or Markdown.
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
NEVER_EXECUTED = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome from a single run.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` when it is
    missing, not a number, negative or not finite.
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
    pass_rate: Fraction | None
    duration_p95: float | None
    outcomes: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute, returning ``None`` if it is unusable."""
    try:
        value = float(raw) if raw is not None else math.nan
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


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
    return CaseResult(identifier, status, _duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in report order.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and XML namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with a ``<skipped>`` child
    was skipped, and any other case passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed XML, or has an unexpected root element.  The
            message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _DECLARATION_RE.search(xml_text):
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


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` when empty."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify the executed (passed/failed) outcomes of one test, in order."""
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


def _aggregate(identifier: str, results: Sequence[CaseResult]) -> TestFlakiness:
    """Summarize the results of one test across all runs."""
    outcomes = tuple(result.status for result in results)
    executed = [status for status in outcomes if status != SKIPPED]
    passed = executed.count(PASSED)
    failed = executed.count(FAILED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed),
        passed=passed,
        failed=failed,
        skipped=outcomes.count(SKIPPED),
        transitions=sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur),
        pass_rate=Fraction(passed, len(executed)) if executed else None,
        duration_p95=_p95(
            [result.duration for result in results if result.duration is not None]
        ),
        outcomes=outcomes,
    )


def classify_runs(runs: Iterable[Iterable[CaseResult]]) -> tuple[TestFlakiness, ...]:
    """Aggregate results of ordered runs (oldest first) into ranked test summaries.

    Tests are ranked by descending transitions, then descending failures,
    then identifier.
    """
    by_test: dict[str, list[CaseResult]] = {}
    for run in runs:
        for result in run:
            by_test.setdefault(result.identifier, []).append(result)
    summaries = (_aggregate(ident, results) for ident, results in by_test.items())
    return tuple(
        sorted(summaries, key=lambda s: (-s.transitions, -s.failed, s.identifier))
    )


def analyze_junit_runs(xml_texts: Iterable[str]) -> tuple[TestFlakiness, ...]:
    """Parse JUnit XML reports of ordered runs (oldest first) and classify them."""
    return classify_runs(parse_junit_run(text) for text in xml_texts)


def render_json(summaries: Iterable[TestFlakiness]) -> str:
    """Render ranked summaries as deterministic JSON with sorted keys.

    ``pass_rate`` is the exact fraction as a ``"passed/executed"`` string (or
    ``null`` when never executed).
    """
    tests = [
        {
            "identifier": s.identifier,
            "classification": s.classification,
            "passed": s.passed,
            "failed": s.failed,
            "skipped": s.skipped,
            "transitions": s.transitions,
            "pass_rate": None if s.pass_rate is None else f"{s.passed}/{s.passed + s.failed}",
            "duration_p95": s.duration_p95,
            "outcomes": list(s.outcomes),
        }
        for s in summaries
    ]
    return json.dumps({"tests": tests}, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(summaries: Iterable[TestFlakiness]) -> str:
    """Render ranked summaries as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped "
        "| Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, s in enumerate(summaries, start=1):
        pass_rate = "n/a" if s.pass_rate is None else f"{float(s.pass_rate) * 100:.2f}%"
        p95 = "n/a" if s.duration_p95 is None else f"{s.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_markdown_cell(s.identifier)} | {s.classification} "
            f"| {pass_rate} | {s.passed} | {s.failed} | {s.skipped} "
            f"| {s.transitions} | {p95} |"
        )
    return "\n".join(lines) + "\n"
