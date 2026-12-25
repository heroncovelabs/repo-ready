"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML document into per-testcase
observations (identifier, outcome, duration).  Documents are parsed with
:mod:`xml.etree.ElementTree`; any ``<!DOCTYPE`` or ``<!ENTITY`` declaration is
rejected before parsing, so no entity is ever defined or expanded.  Failure
messages and captured output are dropped so secrets printed by tests do not
propagate into reports.

``aggregate_runs`` combines the observations of runs given oldest first.
Skipped observations are recorded but do not count as executions.  Using the
executed outcomes in run order, each test is classified as:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: it passed, then failed in every later execution;
- ``flaky``: any other mix of passes and failures.

Tests that were skipped in every run have no executed outcome and are omitted.
Pass and flip rates are exact :class:`~fractions.Fraction` values and the
duration p95 uses the nearest-rank method, so results never depend on float
accumulation order.  ``render_json`` and ``render_markdown`` emit the ranked
triage table deterministically.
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S"}
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_RATE_DIGITS = 6


@dataclass(frozen=True)
class TestObservation:
    """One ``<testcase>`` outcome from a single run.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` when the
    report does not provide one.
    """

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs.

    ``history`` lists every observation in run order.  ``transitions`` counts
    pass/fail changes between consecutive executions and ``flip_rate`` is that
    count divided by the number of possible changes.
    """

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float | None

    @property
    def executed(self) -> int:
        """Number of observations that were not skipped."""
        return self.passed + self.failed

    @property
    def history_symbols(self) -> str:
        """The history as one ``P``/``F``/``S`` letter per observation."""
        return "".join(_HISTORY_SYMBOLS[outcome] for outcome in self.history)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view; exact rates are kept as strings."""
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "history": self.history_symbols,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "executed": self.executed,
            "transitions": self.transitions,
            "pass_rate": round(float(self.pass_rate), _RATE_DIGITS),
            "pass_rate_exact": str(self.pass_rate),
            "flip_rate": round(float(self.flip_rate), _RATE_DIGITS),
            "flip_rate_exact": str(self.flip_rate),
            "duration_p95": self.duration_p95,
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, test_id: str) -> float | None:
    """Parse a ``time`` attribute, rejecting negative or non-finite values."""
    if raw is None or not raw.strip():
        return None
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {test_id!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time attribute for test {test_id!r}")
    return duration


def _observation(testcase: ET.Element) -> TestObservation:
    """Build a :class:`TestObservation` from one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif child_tags & _SKIPPED_TAGS:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestObservation(test_id, outcome, _parse_duration(testcase.get("time"), test_id))


def parse_junit_run(xml_text: str) -> tuple[TestObservation, ...]:
    """Parse one JUnit XML report into observations in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; suites without
    test cases yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed XML, has an unexpected root element or an
            invalid ``time`` attribute.  Messages never include free text
            from the report.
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
        _observation(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` when empty."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in integer math
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes in run order."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _summarise(test_id: str, observations: Sequence[TestObservation]) -> TestFlakiness:
    """Aggregate the observations of one test with at least one execution."""
    history = tuple(observation.outcome for observation in observations)
    executed = [outcome for outcome in history if outcome != SKIPPED]
    transitions = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)
    passed = executed.count(PASSED)
    durations = [
        observation.duration
        for observation in observations
        if observation.outcome != SKIPPED and observation.duration is not None
    ]
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(executed),
        history=history,
        passed=passed,
        failed=len(executed) - passed,
        skipped=len(history) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passed, len(executed)),
        flip_rate=Fraction(transitions, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_p95(durations),
    )


def _rank_key(stats: TestFlakiness) -> tuple[Fraction, int, str]:
    """Order by flip rate, then failure count (both descending), then id."""
    return (-stats.flip_rate, -stats.failed, stats.test_id)


def aggregate_runs(runs: Iterable[Iterable[TestObservation]]) -> tuple[TestFlakiness, ...]:
    """Aggregate observations of runs given oldest first into a ranked table.

    Repeated observations of a test within one run (for example retries)
    are kept in report order.  The result is ranked by flip rate and failure
    count, both descending, with the test id as a tie-breaker.
    """
    by_test: dict[str, list[TestObservation]] = {}
    for run in runs:
        for observation in run:
            by_test.setdefault(observation.test_id, []).append(observation)
    table = [
        _summarise(test_id, observations)
        for test_id, observations in by_test.items()
        if any(observation.outcome != SKIPPED for observation in observations)
    ]
    return tuple(sorted(table, key=_rank_key))


def analyze_junit_runs(xml_runs: Iterable[str]) -> tuple[TestFlakiness, ...]:
    """Parse JUnit XML reports given oldest first and aggregate them."""
    return aggregate_runs(parse_junit_run(xml_text) for xml_text in xml_runs)


def render_json(table: Iterable[TestFlakiness]) -> str:
    """Render the triage table as JSON with sorted keys, in table order."""
    return json.dumps([stats.to_dict() for stats in table], indent=2, sort_keys=True)


def _escape_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(table: Iterable[TestFlakiness]) -> str:
    """Render the triage table as a Markdown table, in table order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Flip rate | Failed | Executed"
        " | Skipped | p95 duration (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, stats in enumerate(table, start=1):
        p95 = "-" if stats.duration_p95 is None else f"{stats.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_escape_cell(stats.test_id)} | {stats.classification}"
            f" | {float(stats.pass_rate):.2%} | {float(stats.flip_rate):.2%}"
            f" | {stats.failed} | {stats.executed} | {stats.skipped} | {p95}"
            f" | `{stats.history_symbols}` |"
        )
    return "\n".join(lines) + "\n"
