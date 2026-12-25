"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
mentions ``<!DOCTYPE`` or ``<!ENTITY`` is rejected before parsing (fail
closed), so no internal or external entities are ever defined or expanded.
Failure messages and captured output are dropped; only test identifiers,
outcomes and durations are kept.

Runs are given oldest first.  For every test seen in at least one run its
executed (passed or failed) outcomes are classified as:

* ``stable_pass``: every executed run passed;
* ``stable_fail``: every executed run failed;
* ``newly_regressed``: one or more passes followed only by failures, up to
  and including the latest executed run;
* ``flaky``: any other mix of passes and failures.

Skipped runs and runs where the test is absent do not count towards the pass
rate.  Tests that were skipped in every run they appear in have no executed
outcome and are left out of the report.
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

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S"}
_ABSENT_CODE = "-"
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in one run.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` if absent.
    """

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs.

    ``history`` has one character per run, oldest first: ``P`` passed,
    ``F`` failed, ``S`` skipped and ``-`` absent.  ``flips`` counts changes
    between pass and fail across consecutive executed runs.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    duration_p95: float | None

    @property
    def pass_rate_text(self) -> str:
        """The exact pass rate as ``passes/executed``, e.g. ``"3/4"``."""
        return f"{self.passes}/{self.passes + self.failures}"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping with the pass rate as text."""
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "flips": self.flips,
            "history": self.history,
            "identifier": self.identifier,
            "pass_rate": self.pass_rate_text,
            "passes": self.passes,
            "skips": self.skips,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test flakiness for a sequence of runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float | None:
    """Parse a ``time`` attribute into non-negative finite seconds."""
    if raw is None or not raw.strip():
        return None
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {identifier!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time attribute for test {identifier!r}")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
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
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in report order.

    Every ``<testcase>`` is collected whatever its nesting under
    ``<testsuites>``/``<testsuite>``; namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with ``<skipped>`` was
    skipped, and any other case passed.  Empty input or empty suites yield an
    empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed XML, or has an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_DECLARATION_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(results: Sequence[CaseResult]) -> dict[str, CaseResult]:
    """Collapse repeated identifiers within one run: worst status, longest duration."""
    merged: dict[str, CaseResult] = {}
    for result in results:
        previous = merged.get(result.identifier)
        if previous is None:
            merged[result.identifier] = result
            continue
        durations = [d for d in (previous.duration, result.duration) if d is not None]
        merged[result.identifier] = CaseResult(
            identifier=result.identifier,
            status=max(previous.status, result.status, key=_STATUS_SEVERITY.__getitem__),
            duration=max(durations) if durations else None,
        )
    return merged


def _p95(values: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` for no values."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes, oldest first."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, history: Sequence[CaseResult | None]) -> TestFlakiness | None:
    """Summarise one test's per-run results, or ``None`` if it never executed."""
    executed = [r.status for r in history if r is not None and r.status != SKIPPED]
    if not executed:
        return None
    passes = executed.count(PASSED)
    durations = [
        r.duration
        for r in history
        if r is not None and r.status != SKIPPED and r.duration is not None
    ]
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed),
        history="".join(
            _ABSENT_CODE if r is None else _HISTORY_CODES[r.status] for r in history
        ),
        passes=passes,
        failures=len(executed) - passes,
        skips=sum(1 for r in history if r is not None and r.status == SKIPPED),
        flips=sum(1 for a, b in zip(executed, executed[1:]) if a != b),
        pass_rate=Fraction(passes, len(executed)),
        duration_p95=_p95(durations),
    )


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked :class:`FlakinessReport`.

    Tests are ranked by flips (most first), then failures (most first), then
    identifier, so the output is fully deterministic.
    """
    merged_runs = [_merge_run(run) for run in runs]
    identifiers = sorted({identifier for run in merged_runs for identifier in run})
    tests = (
        _aggregate(identifier, [run.get(identifier) for run in merged_runs])
        for identifier in identifiers
    )
    ranked = sorted(
        (test for test in tests if test is not None),
        key=lambda t: (-t.flips, -t.failures, t.identifier),
    )
    return FlakinessReport(run_count=len(merged_runs), tests=tuple(ranked))


def classify_junit_reports(xml_reports: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest first) and classify them."""
    return classify_runs([parse_junit_run(text) for text in xml_reports])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    """Make text safe inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
            f"| {test.pass_rate_text} ({float(test.pass_rate):.2%}) "
            f"| {test.failures} | {test.flips} | {p95} | `{test.history}` |"
        )
    if not report.tests:
        lines.append("")
        lines.append("_No executed tests._")
    return "\n".join(lines) + "\n"
