"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML report into a mapping of test id to
:class:`RunOutcome`. Reports are parsed with :mod:`xml.etree.ElementTree`;
any ``<!DOCTYPE`` or ``<!ENTITY`` markup anywhere in the text is rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

``aggregate_runs`` combines per-run outcomes, oldest run first, and classifies
every test from the pass/fail sequence of the runs in which it executed
(skipped runs and runs where the test is absent are ignored):

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. the
  test broke once and has stayed broken;
- ``flaky``: any other mix of passes and failures.

Tests that never executed (skipped or absent everywhere) are not classified
and are listed separately. ``render_json`` and ``render_markdown`` emit the
ranked report deterministically: most pass/fail flips first, then most
failures, then test id.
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
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FORBIDDEN_MARKUP_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_STATUS_PRIORITY = {FAILED: 2, PASSED: 1, SKIPPED: 0}


@dataclass(frozen=True)
class RunOutcome:
    """The outcome of one test in one run; ``duration`` is in seconds."""

    status: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across the ordered runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passed: int
    failed: int
    skipped: int
    flips: int
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed

    @property
    def pass_rate(self) -> Fraction:
        """Exact fraction of executed runs that passed."""
        return Fraction(self.passed, self.executed)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of all tests seen across ``run_count`` runs."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _testcase_outcome(testcase: ET.Element) -> tuple[str, RunOutcome]:
    """Return the test id and outcome of one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return test_id, RunOutcome(status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> dict[str, RunOutcome]:
    """Parse one JUnit XML report into ``{test_id: RunOutcome}``.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected. A case with ``<failure>`` or ``<error>``
    failed, one with ``<skipped>`` was skipped, any other passed. When a test
    id repeats within a run (e.g. retries), the run counts as failed if any
    attempt failed, else passed if any passed; durations are summed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the text contains DOCTYPE/ENTITY markup, is not
            well-formed XML, has an unexpected root or an invalid ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_MARKUP_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    outcomes: dict[str, RunOutcome] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        test_id, outcome = _testcase_outcome(element)
        previous = outcomes.get(test_id)
        if previous is not None:
            status = max(previous.status, outcome.status, key=_STATUS_PRIORITY.__getitem__)
            outcome = RunOutcome(status, previous.duration + outcome.duration)
        outcomes[test_id] = outcome
    return outcomes


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a non-empty, ordered sequence of passed/failed statuses."""
    if FAILED not in statuses:
        return STABLE_PASS
    if PASSED not in statuses:
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if first_failure > 0 and PASSED not in statuses[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(runs: Sequence[Mapping[str, RunOutcome]]) -> FlakinessReport:
    """Aggregate per-run outcomes, oldest run first, into a ranked report."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        history = [run[test_id] for run in runs if test_id in run]
        executed = [outcome for outcome in history if outcome.status != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        statuses = [outcome.status for outcome in executed]
        tests.append(
            TestStats(
                test_id=test_id,
                classification=_classify(statuses),
                passed=statuses.count(PASSED),
                failed=statuses.count(FAILED),
                skipped=len(history) - len(executed),
                flips=sum(1 for a, b in zip(statuses, statuses[1:]) if a != b),
                duration_p95=_p95([outcome.duration for outcome in executed]),
            )
        )
    tests.sort(key=lambda stats: (-stats.flips, -stats.failed, stats.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def analyze_junit_runs(xml_runs: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports, oldest run first, and aggregate them."""
    return aggregate_runs([parse_junit_run(xml_text) for xml_text in xml_runs])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys."""
    summary = {name: 0 for name in CLASSIFICATIONS}
    for stats in report.tests:
        summary[stats.classification] += 1
    payload = {
        "run_count": report.run_count,
        "summary": summary,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": stats.test_id,
                "classification": stats.classification,
                "passed": stats.passed,
                "failed": stats.failed,
                "skipped": stats.skipped,
                "executed": stats.executed,
                "pass_rate": f"{stats.pass_rate.numerator}/{stats.pass_rate.denominator}",
                "pass_rate_percent": round(float(stats.pass_rate) * 100, 2),
                "flips": stats.flips,
                "duration_p95": stats.duration_p95,
            }
            for rank, stats in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 duration (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(stats.test_id)}` | {stats.classification} "
            f"| {stats.passed}/{stats.executed} ({float(stats.pass_rate) * 100:.2f}%) "
            f"| {stats.failed} | {stats.flips} | {stats.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"
