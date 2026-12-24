"""Classify flaky tests by aggregating JUnit XML reports from ordered CI runs.

Each run is parsed with :func:`parse_junit_xml` into per-test outcomes, and
:func:`classify_runs` folds a sequence of runs (oldest first) into one
:class:`FlakinessReport`.  Every test that executed at least once is classified
from its pass/fail history, ignoring runs where it was skipped or absent:

* ``stable_pass`` -- it passed in every run that executed it;
* ``stable_fail`` -- it failed in every run that executed it;
* ``newly_regressed`` -- it passed, then failed in every later run;
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run are listed separately, since they have no
pass/fail history to classify.  Pass rates are exact :class:`~fractions.Fraction`
values and the duration p95 uses the nearest-rank method, so reports are
reproducible across platforms.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing
a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing, so no
entity is ever defined or expanded.
"""

from __future__ import annotations

import json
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
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a report repeats a test case, the most severe status wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is malformed or unsafe to parse."""


@dataclass(frozen=True)
class TestOutcome:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """The aggregated, classified history of one test across runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    statuses: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "statuses": list(self.statuses),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": f"{self.pass_rate.numerator}/{self.pass_rate.denominator}",
            "pass_rate_percent": round(float(self.pass_rate) * 100, 2),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Classified test histories ranked by flakiness, then failure count."""

    run_count: int
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...]

    def summary(self) -> dict[str, int]:
        """Return the number of tests in each classification."""
        counts = dict.fromkeys(CLASSIFICATIONS, 0)
        for test in self.tests:
            counts[test.classification] += 1
        return counts


def parse_junit_xml(xml_text: str) -> tuple[TestOutcome, ...]:
    """Parse one JUnit XML report into outcomes sorted by identifier.

    Accepts a ``<testsuites>`` or ``<testsuite>`` root.  Test cases repeated
    within the report are merged: the most severe status and the longest
    duration win.
    """
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    outcomes: dict[str, TestOutcome] = {}
    for case in root.iter("testcase"):
        outcome = _parse_testcase(case)
        previous = outcomes.get(outcome.identifier)
        if previous is not None:
            outcome = TestOutcome(
                identifier=outcome.identifier,
                status=max(previous.status, outcome.status, key=_SEVERITY.__getitem__),
                duration=max(previous.duration, outcome.duration),
            )
        outcomes[outcome.identifier] = outcome
    return tuple(outcomes[key] for key in sorted(outcomes))


def _parse_testcase(case: ET.Element) -> TestOutcome:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("testcase is missing a name")
    classname = case.get("classname", "").strip()
    identifier = f"{classname}.{name}" if classname else name

    raw_time = case.get("time", "0").strip() or "0"
    try:
        duration = float(raw_time)
    except ValueError:
        raise JUnitParseError(f"invalid time for {identifier}: {raw_time!r}") from None
    if not duration >= 0 or duration == float("inf"):
        raise JUnitParseError(f"invalid time for {identifier}: {raw_time!r}")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestOutcome(identifier=identifier, status=status, duration=duration)


def classify_runs(runs: Sequence[Sequence[TestOutcome]]) -> FlakinessReport:
    """Aggregate per-run outcomes, ordered oldest first, into a report."""
    histories: dict[str, list[TestOutcome]] = {}
    for run in runs:
        for outcome in run:
            histories.setdefault(outcome.identifier, []).append(outcome)

    tests = []
    skipped_only = []
    for identifier in sorted(histories):
        history = _classify(identifier, histories[identifier])
        if history is None:
            skipped_only.append(identifier)
        else:
            tests.append(history)
    tests.sort(key=lambda test: (-test.flips, -test.failures, test.identifier))
    return FlakinessReport(
        run_count=len(runs), tests=tuple(tests), skipped_only=tuple(skipped_only)
    )


def _classify(identifier: str, outcomes: list[TestOutcome]) -> TestHistory | None:
    executed = [outcome for outcome in outcomes if outcome.status != SKIPPED]
    if not executed:
        return None
    statuses = [outcome.status for outcome in executed]
    passes = statuses.count(PASSED)
    failures = len(statuses) - passes
    flips = sum(1 for prev, cur in zip(statuses, statuses[1:]) if prev != cur)

    if failures == 0:
        classification = STABLE_PASS
    elif passes == 0:
        classification = STABLE_FAIL
    elif flips == 1 and statuses[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestHistory(
        identifier=identifier,
        classification=classification,
        statuses=tuple(outcome.status for outcome in outcomes),
        passes=passes,
        failures=failures,
        skips=len(outcomes) - len(executed),
        flips=flips,
        pass_rate=Fraction(passes, len(executed)),
        duration_p95=_nearest_rank_p95([outcome.duration for outcome in executed]),
    )


def _nearest_rank_p95(durations: list[float]) -> float:
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "summary": report.summary(),
        "tests": [test.to_dict() for test in report.tests],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | Skips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        rate = test.pass_rate
        lines.append(
            f"| {rank} | `{_escape_cell(test.identifier)}` | {test.classification} "
            f"| {rate.numerator}/{rate.denominator} ({float(rate):.2%}) "
            f"| {test.failures} | {test.flips} | {test.skips} "
            f"| {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(name)}`" for name in report.skipped_only)
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
