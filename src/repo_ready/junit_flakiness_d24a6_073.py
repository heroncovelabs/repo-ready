"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so entities are never defined or expanded.

Runs are given oldest first.  For every test, skipped outcomes are ignored
and the remaining executed outcomes decide the classification:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - one or more passes followed only by failures up to
  the latest run;
* ``flaky`` - any other mix of passes and failures.

Tests that were skipped in every run have no executed outcome and are left
out of the classification.  Pass rates are exact :class:`fractions.Fraction`
values and the duration p95 uses the nearest-rank method.  Reports are
ranked by pass/fail transitions, then failure count, then test identifier.
"""

from __future__ import annotations

import json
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

_FORBIDDEN_DECLARATIONS = ("<!DOCTYPE", "<!ENTITY")
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
# Within one run a duplicated test case keeps its most severe outcome.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float
    outcomes: tuple[str, ...]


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
    if not duration >= 0.0 or duration == float("inf"):
        raise ValueError(f"invalid time for test {identifier!r}")
    return duration


def _test_result(testcase: ET.Element) -> TestResult:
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
    duration = _parse_duration(testcase.get("time"), identifier)
    return TestResult(identifier=identifier, status=status, duration=duration)


def parse_junit_run(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into per-test results sorted by identifier.

    Every ``<testcase>`` is collected, whatever its nesting under
    ``<testsuites>``/``<testsuite>``.  A case with ``<failure>`` or
    ``<error>`` failed, one with ``<skipped>`` was skipped, any other passed.
    A test reported more than once keeps its most severe outcome and longest
    duration.  Empty input and empty suites yield no results.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed XML, or has an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not xml_text.strip():
        return ()
    upper = xml_text.upper()
    if any(marker in upper for marker in _FORBIDDEN_DECLARATIONS):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None

    merged: dict[str, TestResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _test_result(element)
        previous = merged.get(result.identifier)
        if previous is not None:
            status = max(previous.status, result.status, key=_SEVERITY.__getitem__)
            result = TestResult(
                identifier=result.identifier,
                status=status,
                duration=max(previous.duration, result.duration),
            )
        merged[result.identifier] = result
    return tuple(merged[identifier] for identifier in sorted(merged))


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``durations`` (0 if empty)."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a test from its executed (non-skipped) outcomes, oldest first."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Iterable[Sequence[TestResult]]) -> tuple[TestFlakiness, ...]:
    """Aggregate ordered runs (oldest first) into ranked flakiness records.

    Records are sorted by transitions (descending), failures (descending)
    and identifier.  Tests skipped in every run in which they appear are
    omitted.  Durations of skipped runs do not contribute to the p95.
    """
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        for result in run:
            history.setdefault(result.identifier, []).append(result)

    records = []
    for identifier, results in history.items():
        outcomes = tuple(result.status for result in results)
        executed = [status for status in outcomes if status != SKIPPED]
        if not executed:
            continue
        passes = executed.count(PASSED)
        records.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(executed),
                passes=passes,
                failures=executed.count(FAILED),
                skips=outcomes.count(SKIPPED),
                transitions=sum(a != b for a, b in zip(executed, executed[1:])),
                pass_rate=Fraction(passes, len(executed)),
                duration_p95=_p95(
                    [result.duration for result in results if result.status != SKIPPED]
                ),
                outcomes=outcomes,
            )
        )
    records.sort(key=lambda r: (-r.transitions, -r.failures, r.identifier))
    return tuple(records)


def to_json(records: Iterable[TestFlakiness]) -> str:
    """Render ranked records as deterministic JSON with sorted keys.

    ``pass_rate`` is the exact fraction as a ``"passes/executed"`` string.
    """
    payload = {
        "tests": [
            {
                "classification": record.classification,
                "duration_p95": round(record.duration_p95, 6),
                "failures": record.failures,
                "identifier": record.identifier,
                "outcomes": list(record.outcomes),
                "pass_rate": f"{record.pass_rate.numerator}/{record.pass_rate.denominator}",
                "passes": record.passes,
                "rank": rank,
                "skips": record.skips,
                "transitions": record.transitions,
            }
            for rank, record in enumerate(records, start=1)
        ]
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(records: Iterable[TestFlakiness]) -> str:
    """Render ranked records as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, record in enumerate(records, start=1):
        executed = record.passes + record.failures
        lines.append(
            f"| {rank} | {_markdown_cell(record.identifier)} | {record.classification}"
            f" | {record.passes}/{executed} ({float(record.pass_rate) * 100:.2f}%)"
            f" | {record.failures} | {record.transitions} | {record.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
