"""Aggregate JUnit XML reports from ordered CI runs and classify flaky tests.

Each run is one JUnit XML document (a ``<testsuites>`` or ``<testsuite>``
root).  Documents are parsed with :mod:`xml.etree.ElementTree`; any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` marker is rejected before parsing,
so no entity is ever defined or expanded.

Per run, every test identifier (``classname.name``) gets one outcome: failed
if any of its cases failed or errored, otherwise passed if any case passed,
otherwise skipped.  Its duration is the sum of its case times.

Across the ordered runs a test is classified from its non-skipped outcomes:

* ``stable_pass``: executed at least once and never failed.
* ``stable_fail``: executed at least once and failed in every execution.
* ``newly_regressed``: passed in every earlier execution and failed in the
  most recent one (at least two executions are required).
* ``flaky``: any other mix of passes and failures.
* ``skipped_only``: never executed (skipped in every run it appears in).

Output is deterministic: tests are ranked by flakiness (number of outcome
changes between consecutive executions), then failure count, then identifier.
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
SKIPPED_ONLY = "skipped_only"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED_ONLY)

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_FORBIDDEN_MARKUP_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)")


@dataclass(frozen=True)
class CaseResult:
    """One normalized ``<testcase>`` element."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class RunOutcome:
    """The aggregated outcome of one test identifier within one run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Classification and statistics of one test across all runs."""

    identifier: str
    classification: str
    appearances: int
    executions: int
    passes: int
    failures: int
    skipped: int
    transitions: int
    pass_rate: Fraction | None
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen in an ordered list of runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    """Parse a ``time`` attribute; missing means zero, bad values are errors."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"time attribute must be a finite non-negative number for {identifier!r}")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    """Normalize one ``<testcase>`` element."""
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
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_run_cases(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into its ``<testcase>`` results.

    Every ``<testcase>`` element is included whatever its nesting; namespaces
    are ignored.  An empty or whitespace-only document, or a suite without
    cases, yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed XML, or has an invalid ``time`` attribute.
            Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}")
    if not text.strip():
        return ()
    if _FORBIDDEN_MARKUP_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_outcomes(cases: Sequence[CaseResult]) -> dict[str, RunOutcome]:
    """Collapse one run's cases per identifier.

    A failure in any case makes the identifier failed; otherwise a pass in any
    case makes it passed; otherwise it is skipped.  Durations are summed.
    """
    grouped: dict[str, list[CaseResult]] = {}
    for case in cases:
        grouped.setdefault(case.identifier, []).append(case)

    outcomes: dict[str, RunOutcome] = {}
    for identifier, group in grouped.items():
        statuses = {case.status for case in group}
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        duration = math.fsum(case.duration for case in group)
        outcomes[identifier] = RunOutcome(identifier, status, duration)
    return outcomes


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` for an empty sequence."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a test from its ordered non-skipped statuses."""
    if not statuses:
        return SKIPPED_ONLY
    if FAILED not in statuses:
        return STABLE_PASS
    if PASSED not in statuses:
        return STABLE_FAIL
    if len(statuses) >= 2 and statuses[-1] == FAILED and all(
        status == PASSED for status in statuses[:-1]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _transitions(statuses: Sequence[str]) -> int:
    """Count outcome changes between consecutive executions."""
    return sum(1 for before, after in zip(statuses, statuses[1:]) if before != after)


def classify_runs(runs: Sequence[str]) -> FlakinessReport:
    """Classify every test across ordered JUnit XML runs.

    ``runs`` lists the JUnit XML documents from oldest to newest.  Skipped
    outcomes do not count as executions, so a test skipped in some runs is
    judged only on the runs that executed it.

    Raises:
        TypeError: if ``runs`` is not a sequence of strings.
        ValueError: if ``runs`` is empty, or any document is rejected by
            :func:`parse_run_cases`.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML strings")
    if not runs:
        raise ValueError("at least one run is required")
    for document in runs:
        if not isinstance(document, str):
            raise TypeError("every run must be a JUnit XML str")

    per_test_statuses: dict[str, list[str]] = {}
    per_test_durations: dict[str, list[float]] = {}
    for document in runs:
        for identifier, outcome in sorted(_run_outcomes(parse_run_cases(document)).items()):
            per_test_durations.setdefault(identifier, []).append(outcome.duration)
            if outcome.status != SKIPPED:
                per_test_statuses.setdefault(identifier, []).append(outcome.status)
            else:
                per_test_statuses.setdefault(identifier, [])

    tests: list[TestFlakiness] = []
    for identifier in sorted(per_test_durations):
        statuses = per_test_statuses[identifier]
        executed = [status for status in statuses if status != SKIPPED]
        passes = executed.count(PASSED)
        failures = executed.count(FAILED)
        executions = passes + failures
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(executed),
                appearances=len(per_test_durations[identifier]),
                executions=executions,
                passes=passes,
                failures=failures,
                skipped=len(per_test_durations[identifier]) - executions,
                transitions=_transitions(executed),
                pass_rate=Fraction(passes, executions) if executions else None,
                duration_p95=_p95(per_test_durations[identifier]),
            )
        )
    return FlakinessReport(run_count=len(runs), tests=tuple(tests))


def ranked(report: FlakinessReport) -> tuple[TestFlakiness, ...]:
    """Return tests ranked by flakiness, then failure count, then identifier."""
    return tuple(
        sorted(
            report.tests,
            key=lambda test: (-test.transitions, -test.failures, test.identifier),
        )
    )


def _format_rate(rate: Fraction | None) -> str:
    """Render a pass rate as a percentage with two decimals."""
    if rate is None:
        return "n/a"
    return f"{float(rate) * 100:.2f}%"


def _format_p95(value: float | None) -> str:
    """Render a p95 duration in seconds with three decimals."""
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "appearances": test.appearances,
                "executions": test.executions,
                "passes": test.passes,
                "failures": test.failures,
                "skipped": test.skipped,
                "transitions": test.transitions,
                "pass_rate": None if test.pass_rate is None else float(test.pass_rate),
                "duration_p95": test.duration_p95,
            }
            for test in ranked(report)
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render a Markdown triage table ranked like :func:`ranked`."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(ranked(report), start=1):
        lines.append(
            f"| {rank} | {test.identifier} | {test.classification} | "
            f"{_format_rate(test.pass_rate)} | {test.failures} | "
            f"{test.transitions} | {_format_p95(test.duration_p95)} |"
        )
    return "\n".join(lines) + "\n"
