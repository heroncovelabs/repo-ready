"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is parsed with :func:`parse_junit_run` and the runs, oldest first,
are aggregated by :func:`classify_runs`.  For every test the outcomes of the
runs that actually executed it (skipped runs and runs where the test is absent
are ignored) decide its classification:

* ``stable_pass``: every executed run passed.
* ``stable_fail``: every executed run failed.
* ``newly_regressed``: one or more passes followed only by failures up to the
  latest executed run.
* ``flaky``: any other mix of passes and failures.
* ``skipped``: the test was never executed, so it cannot be judged.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs, so results are reproducible
bit-for-bit.  :func:`render_json` and :func:`render_markdown` emit the triage
table ranked by flakiness (outcome flips), then failure count, then test id.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Any document that
mentions ``<!DOCTYPE`` or ``<!ENTITY`` is rejected before parsing, so no
entity is ever defined or expanded.  Failure messages and captured output are
never read, so secrets printed by tests do not reach the report.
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
NEVER_RUN = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Fail closed: reject the markup anywhere in the document, in any case.
_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Merge priority for a test reported more than once within one run.
_OUTCOME_RANK = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class CaseResult:
    """The outcome and duration in seconds of one test case in one run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across all runs, oldest run first.

    ``history`` holds one outcome per run, or ``None`` where the test was not
    reported.  ``pass_rate`` and ``duration_p95`` are ``None`` when the test
    was never executed.
    """

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str | None, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction | None
    duration_p95: float | None

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, test_id: str) -> float:
    """Parse a ``time`` attribute; a missing one counts as zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {test_id!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time attribute for test {test_id!r}")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    duration = _parse_duration(testcase.get("time"), test_id)
    return CaseResult(test_id=test_id, outcome=outcome, duration=duration)


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one CI run's JUnit XML report into per-test results.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and namespaces are ignored.  A test reported
    more than once is merged: failed beats passed beats skipped, and the
    durations are summed.  Results are sorted by test id; an empty suite
    yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document is empty, mentions a DOCTYPE or ENTITY
            declaration, is malformed, has an unexpected root element or an
            invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not xml_text.strip():
        raise ValueError("JUnit XML report is empty")
    if _FORBIDDEN_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    merged: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _case_result(element)
        previous = merged.get(result.test_id)
        if previous is not None:
            outcome = max(previous.outcome, result.outcome, key=_OUTCOME_RANK.__getitem__)
            result = CaseResult(result.test_id, outcome, previous.duration + result.duration)
        merged[result.test_id] = result
    return tuple(merged[test_id] for test_id in sorted(merged))


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` if empty."""
    if not durations:
        return None
    rank = (95 * len(durations) + 99) // 100  # ceil(0.95 * n) in exact integers
    return sorted(durations)[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a test from its executed outcomes, oldest first."""
    if not executed:
        return NEVER_RUN
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(outcome == FAILED for outcome in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _test_stats(test_id: str, results: Sequence[CaseResult | None]) -> TestStats:
    """Aggregate one test's per-run results into :class:`TestStats`."""
    ran = [r for r in results if r is not None and r.outcome != SKIPPED]
    executed = [r.outcome for r in ran]
    passes = executed.count(PASSED)
    flips = sum(1 for before, after in zip(executed, executed[1:]) if before != after)
    return TestStats(
        test_id=test_id,
        classification=_classify(executed),
        history=tuple(None if r is None else r.outcome for r in results),
        passes=passes,
        failures=len(executed) - passes,
        skips=sum(1 for r in results if r is not None and r.outcome == SKIPPED),
        flips=flips,
        pass_rate=Fraction(passes, len(executed)) if executed else None,
        duration_p95=_p95([r.duration for r in ran]),
    )


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> tuple[TestStats, ...]:
    """Aggregate ordered runs (oldest first) into a ranked triage table.

    Tests are ranked by flips (outcome changes between consecutive executed
    runs) descending, then failures descending, then test id ascending.

    Raises:
        ValueError: if a run reports the same test id twice.
    """
    by_test: dict[str, list[CaseResult | None]] = {}
    for index, run in enumerate(runs):
        for result in run:
            history = by_test.setdefault(result.test_id, [None] * len(runs))
            if history[index] is not None:
                raise ValueError(f"run {index} reports test {result.test_id!r} twice")
            history[index] = result

    stats = [_test_stats(test_id, results) for test_id, results in by_test.items()]
    stats.sort(key=lambda s: (-s.flips, -s.failures, s.test_id))
    return tuple(stats)


def _format_fraction(value: Fraction | None) -> str | None:
    """Render an exact fraction as ``numerator/denominator``."""
    if value is None:
        return None
    return f"{value.numerator}/{value.denominator}"


def render_json(stats: Sequence[TestStats]) -> str:
    """Render the triage table as deterministic, key-sorted JSON."""
    summary = dict.fromkeys(
        (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, NEVER_RUN), 0
    )
    for entry in stats:
        summary[entry.classification] += 1
    tests = [
        {
            "rank": rank,
            "test_id": entry.test_id,
            "classification": entry.classification,
            "history": list(entry.history),
            "passes": entry.passes,
            "failures": entry.failures,
            "skips": entry.skips,
            "flips": entry.flips,
            "pass_rate": _format_fraction(entry.pass_rate),
            "duration_p95": entry.duration_p95,
        }
        for rank, entry in enumerate(stats, start=1)
    ]
    return json.dumps({"summary": summary, "tests": tests}, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    """Escape a value so it cannot break a Markdown table row."""
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(stats: Sequence[TestStats]) -> str:
    """Render the triage table as a Markdown table in ranked order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, entry in enumerate(stats, start=1):
        if entry.pass_rate is None:
            pass_rate = "n/a"
        else:
            percent = float(entry.pass_rate * 100)
            pass_rate = f"{entry.passes}/{entry.executed} ({percent:.2f}%)"
        p95 = "n/a" if entry.duration_p95 is None else f"{entry.duration_p95:.3f}"
        lines.append(
            f"| {rank} | `{_markdown_cell(entry.test_id)}` | {entry.classification} "
            f"| {pass_rate} | {entry.failures} | {entry.flips} | {p95} |"
        )
    return "\n".join(lines) + "\n"
