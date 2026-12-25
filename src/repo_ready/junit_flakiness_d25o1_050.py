"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree` into
per-test outcomes.  Any document containing a ``<!DOCTYPE`` or ``<!ENTITY``
declaration is rejected before parsing, so no entity is ever defined or
expanded.

Runs are then aggregated oldest-first.  Skipped outcomes are ignored; only
executed (passed or failed) runs count.  Each test that executed at least once
is classified as:

* ``stable_pass`` -- passed in every executed run;
* ``stable_fail`` -- failed in every executed run;
* ``newly_regressed`` -- passed at first, then failed in every executed run
  from its first failure onwards;
* ``flaky`` -- any other mix of passes and failures.

Pass rates and flakiness (the share of consecutive executed runs whose
outcome changed) are exact :class:`fractions.Fraction` values.  The duration
p95 uses the nearest-rank method over executed runs.  Reports are ranked by
flakiness, then failure count, then test identifier, and rendered as JSON or
Markdown deterministically.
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
CLASSIFICATIONS = (NEWLY_REGRESSED, FLAKY, STABLE_FAIL, STABLE_PASS)

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class TestOutcome:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view; fractions become exact strings."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "history": list(self.history),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "executed": self.executed,
            "pass_rate": str(self.pass_rate),
            "flakiness": str(self.flakiness),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked flakiness results for a sequence of CI runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, including empty ones."""
        return {
            name: sum(1 for test in self.tests if test.classification == name)
            for name in CLASSIFICATIONS
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing means zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw.replace(",", ""))
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _testcase_outcome(testcase: ET.Element) -> TestOutcome:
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
    return TestOutcome(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[TestOutcome, ...]:
    """Parse one run's JUnit XML report into outcomes sorted by identifier.

    The root must be ``<testsuites>`` or ``<testsuite>``; empty suites yield
    no outcomes.  A test reported more than once in the same run (for example
    by a rerun plugin) is merged: the worst status wins (failed over passed
    over skipped) and durations are summed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is empty or malformed, has an unexpected root element, or carries
            an invalid ``time`` attribute.  Messages never echo document
            content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    if not xml_text.strip():
        raise ValueError("JUnit XML report is empty")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    merged: dict[str, TestOutcome] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        outcome = _testcase_outcome(element)
        previous = merged.get(outcome.identifier)
        if previous is not None:
            status = max(
                previous.status, outcome.status, key=_STATUS_SEVERITY.__getitem__
            )
            outcome = TestOutcome(
                outcome.identifier, status, previous.duration + outcome.duration
            )
        merged[outcome.identifier] = outcome
    return tuple(merged[identifier] for identifier in sorted(merged))


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; zero for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a test from its executed (passed/failed) statuses in order."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if executed[0] == PASSED and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(
    identifier: str, history: tuple[str, ...], durations: list[float]
) -> TestFlakiness:
    """Build the :class:`TestFlakiness` for one executed test."""
    executed = [status for status in history if status in (PASSED, FAILED)]
    passes = executed.count(PASSED)
    transitions = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    flakiness = (
        Fraction(transitions, len(executed) - 1) if len(executed) > 1 else Fraction(0)
    )
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed),
        history=history,
        passes=passes,
        failures=len(executed) - passes,
        skips=history.count(SKIPPED),
        pass_rate=Fraction(passes, len(executed)),
        flakiness=flakiness,
        duration_p95=_p95(durations),
    )


def classify_runs(runs: Sequence[Sequence[TestOutcome]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report.

    A test missing from a run is treated as skipped there.  Tests that never
    executed (skipped or absent in every run) are left out of the report.
    Tests are ranked by flakiness descending, then failures descending, then
    identifier ascending.
    """
    by_test: dict[str, dict[int, TestOutcome]] = {}
    for index, run in enumerate(runs):
        for outcome in run:
            by_test.setdefault(outcome.identifier, {})[index] = outcome

    tests = []
    for identifier, per_run in by_test.items():
        history = tuple(
            per_run[index].status if index in per_run else SKIPPED
            for index in range(len(runs))
        )
        if PASSED not in history and FAILED not in history:
            continue
        durations = [
            outcome.duration
            for outcome in per_run.values()
            if outcome.status != SKIPPED
        ]
        tests.append(_aggregate(identifier, history, durations))

    tests.sort(key=lambda test: (-test.flakiness, -test.failures, test.identifier))
    return FlakinessReport(run_count=len(runs), tests=tuple(tests))


def analyze_junit_runs(xml_reports: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports of ordered CI runs and classify their tests."""
    return classify_runs([parse_junit_run(text) for text in xml_reports])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "counts": report.counts(),
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a ranked Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(test.identifier)}` | {test.classification} "
            f"| {test.passes}/{test.executed} | {test.failures} "
            f"| {test.flakiness} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    return "\n".join(lines) + "\n"
