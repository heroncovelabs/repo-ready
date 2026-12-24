"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any report that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before it
reaches the parser, so entities are never defined or expanded.

Outcomes are aggregated per test identifier (``classname.name``) across runs
given oldest first.  Skipped executions do not count towards pass rates or
durations.  Executed outcomes classify a test as:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures;
* ``skipped`` -- the test was never executed (skipped in every run).

Reports are ranked by flakiness (number of pass/fail transitions), then by
failure count, then by identifier, and rendered as sorted JSON or Markdown.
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

_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_UNSAFE_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class UnsafeXMLError(ValueError):
    """Raised when a report declares a DOCTYPE or ENTITY."""


@dataclass(frozen=True)
class TestOutcome:
    """The outcome of one test case in a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    statuses: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction | None
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view of this history."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "statuses": list(self.statuses),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "transitions": self.transitions,
            "pass_rate": None if self.pass_rate is None else str(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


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


def _testcase_outcome(testcase: ET.Element) -> TestOutcome:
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
    duration = _parse_duration(testcase.get("time"), identifier)
    return TestOutcome(identifier=identifier, status=status, duration=duration)


def _merge(first: TestOutcome, second: TestOutcome) -> TestOutcome:
    """Combine repeated cases of one run: the most severe status wins."""
    status = max(first.status, second.status, key=_STATUS_SEVERITY.__getitem__)
    return TestOutcome(
        identifier=first.identifier,
        status=status,
        duration=max(first.duration, second.duration),
    )


def parse_junit_xml(xml_text: str) -> tuple[TestOutcome, ...]:
    """Parse one JUnit XML report into outcomes sorted by identifier.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected.  A case with a ``<failure>`` or ``<error>``
    child failed, one with ``<skipped>`` was skipped, and any other passed.
    A test reported more than once in the same run keeps its most severe
    status and longest duration.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        UnsafeXMLError: if the report declares a DOCTYPE or ENTITY.
        ValueError: if the report is empty, malformed, has an unexpected root
            element or an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _UNSAFE_DECLARATION_RE.search(xml_text):
        raise UnsafeXMLError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    if not xml_text.strip():
        raise ValueError("JUnit XML report is empty")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    outcomes: dict[str, TestOutcome] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        outcome = _testcase_outcome(element)
        previous = outcomes.get(outcome.identifier)
        outcomes[outcome.identifier] = (
            outcome if previous is None else _merge(previous, outcome)
        )
    return tuple(outcomes[identifier] for identifier in sorted(outcomes))


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` when empty."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = math.ceil(len(ordered) * 95 / 100)
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify the executed (non-skipped) statuses of a test, oldest first."""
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


def _history(identifier: str, outcomes: Sequence[TestOutcome]) -> TestHistory:
    """Aggregate the ordered outcomes of one test."""
    executed = [outcome for outcome in outcomes if outcome.status != SKIPPED]
    executed_statuses = [outcome.status for outcome in executed]
    passed = executed_statuses.count(PASSED)
    transitions = sum(
        1
        for before, after in zip(executed_statuses, executed_statuses[1:])
        if before != after
    )
    return TestHistory(
        identifier=identifier,
        classification=_classify(executed_statuses),
        statuses=tuple(outcome.status for outcome in outcomes),
        passed=passed,
        failed=len(executed) - passed,
        skipped=len(outcomes) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passed, len(executed)) if executed else None,
        duration_p95=_p95([outcome.duration for outcome in executed]),
    )


def _rank_key(history: TestHistory) -> tuple[int, int, str]:
    return (-history.transitions, -history.failed, history.identifier)


def aggregate_runs(runs: Iterable[Sequence[TestOutcome]]) -> tuple[TestHistory, ...]:
    """Aggregate per-run outcomes (oldest run first) into ranked histories.

    A test absent from a run simply has no outcome for that run.  Histories
    are ranked by transitions, then failures (both descending), then
    identifier.
    """
    by_identifier: dict[str, list[TestOutcome]] = {}
    for run in runs:
        for outcome in run:
            by_identifier.setdefault(outcome.identifier, []).append(outcome)
    histories = (
        _history(identifier, outcomes) for identifier, outcomes in by_identifier.items()
    )
    return tuple(sorted(histories, key=_rank_key))


def analyze_junit_runs(xml_texts: Iterable[str]) -> tuple[TestHistory, ...]:
    """Parse JUnit XML reports (oldest run first) and aggregate them."""
    return aggregate_runs(parse_junit_xml(text) for text in xml_texts)


def render_json(histories: Iterable[TestHistory]) -> str:
    """Render ranked histories as deterministic JSON with sorted keys."""
    ranked = sorted(histories, key=_rank_key)
    counts: dict[str, int] = {}
    for history in ranked:
        counts[history.classification] = counts.get(history.classification, 0) + 1
    report = {
        "summary": counts,
        "tests": [history.to_dict() for history in ranked],
    }
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def _format_rate(rate: Fraction | None) -> str:
    return "n/a" if rate is None else f"{float(rate) * 100:.1f}%"


def _format_duration(duration: float | None) -> str:
    return "n/a" if duration is None else f"{duration:.3f}"


def render_markdown(histories: Iterable[TestHistory]) -> str:
    """Render ranked histories as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped "
        "| Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, history in enumerate(sorted(histories, key=_rank_key), start=1):
        test = history.identifier.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test}` | {history.classification} "
            f"| {_format_rate(history.pass_rate)} | {history.passed} "
            f"| {history.failed} | {history.skipped} | {history.transitions} "
            f"| {_format_duration(history.duration_p95)} |"
        )
    return "\n".join(lines) + "\n"
