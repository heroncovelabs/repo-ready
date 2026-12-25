"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is a JUnit XML document (a ``<testsuites>`` or ``<testsuite>``
root) parsed with :mod:`xml.etree.ElementTree`.  Documents containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before
parsing, so no entity is ever defined or expanded.

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are classified as:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - one or more passes followed only by failures;
* ``flaky`` - any other mix of passes and failures.

Tests that were skipped in every run they appear in are not classified and
are listed separately.  Pass rates and flakiness are exact fractions; the
duration p95 uses the nearest-rank method, so it is always an observed value.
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

_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class TestOutcome:
    """The outcome of one test case in a single run."""

    __test__ = False  # not a pytest test class

    test_id: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all runs, oldest run first."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests in triage order plus the never-executed test ids."""

    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute; reject negative or non-finite values."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid testcase time {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid testcase time {raw!r}")
    return value


def _testcase_outcome(testcase: ET.Element) -> TestOutcome:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestOutcome(test_id, status, _parse_duration(testcase.get("time")))


def _merge(first: TestOutcome, second: TestOutcome) -> TestOutcome:
    """Combine duplicate cases in one run: worst status, longest duration."""
    status = max(first.status, second.status, key=_STATUS_SEVERITY.__getitem__)
    durations = [d for d in (first.duration, second.duration) if d is not None]
    return TestOutcome(first.test_id, status, max(durations, default=None))


def parse_junit_run(xml_text: str | bytes) -> dict[str, TestOutcome]:
    """Parse one JUnit XML run into outcomes keyed by sorted test id.

    A case with a ``<failure>`` or ``<error>`` child failed, one with a
    ``<skipped>`` child was skipped and any other case passed.  A test id
    repeated within the run keeps its worst status and longest duration.

    Raises:
        TypeError: if ``xml_text`` is neither ``str`` nor ``bytes``.
        ValueError: if the document is not UTF-8, declares a DOCTYPE or
            ENTITY, is malformed, has an unexpected root element, or has an
            invalid ``time`` attribute.
    """
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("JUnit XML bytes must be UTF-8 encoded") from None
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be str or bytes")
    if _DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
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
        previous = outcomes.get(outcome.test_id)
        outcomes[outcome.test_id] = outcome if previous is None else _merge(previous, outcome)
    return dict(sorted(outcomes.items()))


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` when empty."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(len(ordered) * 95 / 100) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of passed/failed statuses, oldest first."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _test_stats(test_id: str, outcomes: Sequence[TestOutcome]) -> TestStats:
    """Aggregate one test's outcomes, which include at least one executed run."""
    statuses = tuple(outcome.status for outcome in outcomes)
    executed = [status for status in statuses if status != SKIPPED]
    flips = sum(1 for prev, curr in zip(executed, executed[1:]) if prev != curr)
    return TestStats(
        test_id=test_id,
        classification=_classify(executed),
        outcomes=statuses,
        passes=executed.count(PASSED),
        failures=executed.count(FAILED),
        skips=statuses.count(SKIPPED),
        pass_rate=Fraction(executed.count(PASSED), len(executed)),
        flakiness=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_p95(
            [o.duration for o in outcomes if o.status != SKIPPED and o.duration is not None]
        ),
    )


def aggregate_runs(runs: Sequence[Mapping[str, TestOutcome]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a triage-ordered report.

    Tests are ranked by flakiness (status flips per consecutive executed
    pair), then failure count, both descending, then by test id.  A test only
    contributes outcomes for the runs it appears in.
    """
    history: dict[str, list[TestOutcome]] = {}
    for run in runs:
        for test_id, outcome in run.items():
            history.setdefault(test_id, []).append(outcome)

    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for test_id, outcomes in history.items():
        if all(outcome.status == SKIPPED for outcome in outcomes):
            skipped_only.append(test_id)
        else:
            tests.append(_test_stats(test_id, outcomes))
    tests.sort(key=lambda s: (-s.flakiness, -s.failures, s.test_id))
    return FlakinessReport(tests=tuple(tests), skipped_only=tuple(sorted(skipped_only)))


def analyze_junit_runs(xml_runs: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents (oldest run first) and aggregate them."""
    return aggregate_runs([parse_junit_run(xml_text) for xml_text in xml_runs])


def _stats_to_dict(stats: TestStats) -> dict[str, object]:
    return {
        "test_id": stats.test_id,
        "classification": stats.classification,
        "outcomes": list(stats.outcomes),
        "passes": stats.passes,
        "failures": stats.failures,
        "skips": stats.skips,
        "pass_rate": str(stats.pass_rate),
        "flakiness": str(stats.flakiness),
        "duration_p95": stats.duration_p95,
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys.

    Fractions are emitted as exact ``"numerator/denominator"`` strings.
    """
    payload = {
        "tests": [_stats_to_dict(stats) for stats in report.tests],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape text for use inside a Markdown table cell."""
    return " ".join(text.split()).replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranking order."""
    lines = [
        "| Rank | Test | Classification | Flakiness | Failures | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        p95 = "-" if stats.duration_p95 is None else f"{stats.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(stats.test_id)} | {stats.classification} "
            f"| {stats.flakiness} | {stats.failures} "
            f"| {stats.pass_rate} ({float(stats.pass_rate):.2%}) | {p95} |"
        )
    if report.skipped_only:
        skipped = ", ".join(_md_cell(test_id) for test_id in report.skipped_only)
        lines.extend(["", f"Skipped in every run: {skipped}"])
    return "\n".join(lines) + "\n"
