"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere in its text is
rejected before parsing (fail-closed), so no entity is ever defined or
expanded.  Malformed XML and unexpected root elements are rejected too.

Runs are given oldest first.  For every test, only runs in which it actually
executed (passed or failed) count towards its classification:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - one or more passes followed only by failures;
* ``flaky`` - any other mix of passes and failures.

Tests that were skipped in every run they appeared in are reported as
skipped and are not classified.  Pass rates are exact fractions and duration
p95 uses the nearest-rank method over executed runs.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# Within one run, a test reported more than once keeps its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a report is malformed or not a JUnit testsuite document."""


class UnsafeXMLError(JUnitParseError):
    """Raised when a report declares a DOCTYPE or ENTITY."""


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
    classification: str | None
    passes: int
    failures: int
    skips: int
    transitions: int
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction | None:
        """Exact share of executed runs that passed, or ``None`` if never run."""
        if not self.executed:
            return None
        return Fraction(self.passes, self.executed)

    @property
    def flakiness(self) -> Fraction:
        """Share of consecutive executed runs whose outcome flipped."""
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.transitions, self.executed - 1)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view of this record."""
        pass_rate = self.pass_rate
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "flakiness": _fraction_text(self.flakiness),
            "identifier": self.identifier,
            "pass_rate": None if pass_rate is None else _fraction_text(pass_rate),
            "passes": self.passes,
            "skips": self.skips,
            "transitions": self.transitions,
        }


def parse_junit_xml(source: str | bytes) -> dict[str, TestOutcome]:
    """Parse one JUnit XML report into outcomes keyed by test identifier.

    The identifier is ``classname.name``, or just ``name`` without a class.
    """
    if isinstance(source, bytes):
        try:
            source = source.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("report is not valid UTF-8") from exc
    if _FORBIDDEN_DECLARATION_RE.search(source):
        raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(source)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    outcomes: dict[str, TestOutcome] = {}
    for case in root.iter("testcase"):
        outcome = _parse_testcase(case)
        previous = outcomes.get(outcome.identifier)
        if previous is None or (
            _OUTCOME_SEVERITY[outcome.status] > _OUTCOME_SEVERITY[previous.status]
        ):
            outcomes[outcome.identifier] = outcome
    return outcomes


def _parse_testcase(case: ET.Element) -> TestOutcome:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "").strip()
    identifier = f"{classname}.{name}" if classname else name

    raw_time = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time for {identifier}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time for {identifier}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestOutcome(identifier, status, duration)


def classify_runs(
    runs: Sequence[Mapping[str, TestOutcome]],
) -> list[TestFlakiness]:
    """Aggregate ordered runs (oldest first) and rank the tests for triage."""
    histories: dict[str, list[TestOutcome]] = {}
    for run in runs:
        for identifier, outcome in run.items():
            histories.setdefault(identifier, []).append(outcome)
    records = [_aggregate(name, history) for name, history in histories.items()]
    return sorted(records, key=_rank_key)


def analyze_reports(reports: Sequence[str | bytes]) -> list[TestFlakiness]:
    """Parse ordered JUnit XML reports and classify every test."""
    return classify_runs([parse_junit_xml(report) for report in reports])


def _aggregate(identifier: str, history: Sequence[TestOutcome]) -> TestFlakiness:
    executed = [outcome for outcome in history if outcome.status != SKIPPED]
    statuses = [outcome.status for outcome in executed]
    passes = statuses.count(PASSED)
    failures = statuses.count(FAILED)
    transitions = sum(1 for prev, cur in zip(statuses, statuses[1:]) if prev != cur)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(statuses, transitions),
        passes=passes,
        failures=failures,
        skips=len(history) - len(executed),
        transitions=transitions,
        duration_p95=_p95([outcome.duration for outcome in executed]),
    )


def _classify(statuses: Sequence[str], transitions: int) -> str | None:
    if not statuses:
        return None
    if transitions == 0:
        return STABLE_PASS if statuses[0] == PASSED else STABLE_FAIL
    if transitions == 1 and statuses[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; ``0.0`` when there are no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def _rank_key(record: TestFlakiness) -> tuple[Fraction, int, str]:
    return (-record.flakiness, -record.failures, record.identifier)


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def render_json(records: Sequence[TestFlakiness]) -> str:
    """Render ranked records and per-class counts as deterministic JSON."""
    summary = {
        name: 0 for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED)
    }
    for record in records:
        summary[record.classification or SKIPPED] += 1
    payload = {
        "summary": summary,
        "tests": [record.to_dict() for record in records],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(records: Sequence[TestFlakiness]) -> str:
    """Render ranked records as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, record in enumerate(records, start=1):
        pass_rate = record.pass_rate
        cells = [
            str(rank),
            _escape_cell(record.identifier),
            record.classification or SKIPPED,
            "n/a" if pass_rate is None else _fraction_text(pass_rate),
            str(record.failures),
            _fraction_text(record.flakiness),
            f"{record.duration_p95:.3f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
