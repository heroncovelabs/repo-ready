"""Classify flaky tests across an ordered series of JUnit XML CI runs.

Each run is a JUnit XML document (``<testsuites>`` or a bare ``<testsuite>``)
parsed with :mod:`xml.etree.ElementTree`.  Documents containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before
parsing, so no entity is ever defined or expanded (fail-closed).

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are aggregated and the test is classified as:

``stable_pass``
    every executed run passed.
``stable_fail``
    every executed run failed.
``newly_regressed``
    one or more passing runs followed only by failing runs, e.g. ``P P F F``.
``flaky``
    any other mix of passes and failures, e.g. ``P F P``.

Tests that were skipped in every run carry no signal; they are reported as
``never_executed`` instead of being classified.  Pass rates and flakiness are
exact :class:`fractions.Fraction` values; the duration p95 uses the
nearest-rank method over executed runs.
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
# Within one run a repeated test id keeps its worst outcome.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome and duration (seconds) of one test id within one run."""

    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view with exact rates as ``"n/d"``."""
        return {
            "classification": self.classification,
            "duration_p95": round(self.duration_p95, 6),
            "failures": self.failures,
            "flakiness": _fraction_text(self.flakiness),
            "id": self.identifier,
            "outcomes": list(self.outcomes),
            "pass_rate": _fraction_text(self.pass_rate),
            "passes": self.passes,
            "skips": self.skips,
            "transitions": self.transitions,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classifications plus tests that never executed."""

    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]
    run_count: int


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time attribute is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be finite and >= 0")
    return value


def _case_result(testcase: ET.Element) -> tuple[str, CaseResult]:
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
    return identifier, CaseResult(status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into ``{test id: CaseResult}``.

    The test id is ``classname.name``.  A case with a ``<failure>`` or
    ``<error>`` child failed, one with ``<skipped>`` was skipped, any other
    passed.  If an id repeats within the report its worst outcome is kept and
    the durations are summed.  Whitespace-only input is an empty run.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE/ENTITY declaration, is
            malformed, or has an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not xml_text.strip():
        return {}
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in {"testsuites", "testsuite"}:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        identifier, result = _case_result(element)
        previous = results.get(identifier)
        if previous is not None:
            status = max(previous.status, result.status, key=_SEVERITY.__getitem__)
            result = CaseResult(status, previous.duration + result.duration)
        results[identifier] = result
    return results


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(outcome == FAILED for outcome in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, history: Sequence[CaseResult | None]) -> TestFlakiness | None:
    present = [result for result in history if result is not None]
    executed = [result for result in present if result.status != SKIPPED]
    if not executed:
        return None
    statuses = [result.status for result in executed]
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    passes = statuses.count(PASSED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(statuses),
        outcomes=tuple("-" if result is None else result.status for result in history),
        passes=passes,
        failures=statuses.count(FAILED),
        skips=len(present) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passes, len(statuses)),
        flakiness=Fraction(transitions, len(statuses) - 1) if len(statuses) > 1 else Fraction(0),
        duration_p95=_p95([result.duration for result in executed]),
    )


def _rank_key(test: TestFlakiness) -> tuple[Fraction, int, str]:
    return (-test.flakiness, -test.failures, test.identifier)


def classify_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML reports (oldest first) into a ranked report.

    Tests are ranked by flakiness (pass/fail transitions per executed run
    gap), then failure count, both descending, then test id.  A test missing
    from a run is recorded as ``"-"`` in its outcomes and not counted.
    """
    parsed = [parse_junit_run(text) for text in runs]
    identifiers = sorted({identifier for run in parsed for identifier in run})
    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier in identifiers:
        aggregated = _aggregate(identifier, [run.get(identifier) for run in parsed])
        if aggregated is None:
            never_executed.append(identifier)
        else:
            tests.append(aggregated)
    return FlakinessReport(
        tests=tuple(sorted(tests, key=_rank_key)),
        never_executed=tuple(never_executed),
        run_count=len(parsed),
    )


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "never_executed": list(report.never_executed),
        "run_count": report.run_count,
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Flakiness | Failures | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
            f"| {_fraction_text(test.pass_rate)} | {_fraction_text(test.flakiness)} "
            f"| {test.failures} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.never_executed:
        lines += ["", "Never executed (skipped in every run):", ""]
        lines += [f"- {_escape_cell(identifier)}" for identifier in report.never_executed]
    return "\n".join(lines) + "\n"
