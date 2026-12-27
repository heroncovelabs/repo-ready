"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Parsing is
fail-closed: any document containing a ``<!DOCTYPE`` or ``<!ENTITY``
declaration (anywhere, in any letter case) is rejected before it reaches the
XML parser, so no entity is ever defined or expanded.  Free text such as
failure messages is dropped and never echoed in error messages.

Runs are aggregated in the order given (oldest first).  Skipped executions,
and runs in which a test does not appear, are ignored when computing outcomes.
From the remaining pass/fail sequence each test is classified as:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Tests that were never executed (skipped or absent in every run) are not
classified; they are listed separately as ``never_executed``.

Pass rates and flakiness are exact :class:`~fractions.Fraction` values.
Flakiness is the number of pass/fail transitions divided by the number of
possible transitions.  The duration p95 uses the nearest-rank method over
executed (non-skipped) runs that report a ``time`` attribute.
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
# Severity used to merge duplicate cases within one run: worst outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is rejected or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcome of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float | None
    history: tuple[str, ...]


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test statistics plus tests that never executed."""

    run_count: int
    tests: tuple[TestStats, ...]
    never_executed: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float | None:
    """Parse a ``time`` attribute; missing is ``None``, invalid is an error."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise JUnitParseError(f"invalid time attribute for {identifier}") from None
    if not math.isfinite(value) or value < 0:
        raise JUnitParseError(f"invalid time attribute for {identifier}")
    return value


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


def _merge(first: CaseResult, second: CaseResult) -> CaseResult:
    """Merge duplicate cases of one run: worst status, summed durations."""
    status = max(first.status, second.status, key=_SEVERITY.__getitem__)
    durations = [d for d in (first.duration, second.duration) if d is not None]
    duration = sum(durations) if durations else None
    return CaseResult(identifier=first.identifier, status=status, duration=duration)


def parse_junit_xml(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into results keyed by test identifier.

    Every ``<testcase>`` under ``<testsuites>``/``<testsuite>`` is collected,
    whatever its nesting; namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with ``<skipped>`` was
    skipped, any other case passed.  Duplicate identifiers within a report
    are merged (failure beats pass beats skip).  Empty input, or suites with
    no test cases, yield an empty mapping.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        JUnitParseError: if the document contains a DOCTYPE or ENTITY
            declaration, is not well-formed, or has an invalid ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if _FORBIDDEN_DECL_RE.search(text):
        raise JUnitParseError("JUnit XML with DOCTYPE/ENTITY declarations is rejected")
    if not text.strip():
        return {}
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise JUnitParseError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in {"testsuites", "testsuite"}:
        raise JUnitParseError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        case = _case_result(element)
        previous = results.get(case.identifier)
        results[case.identifier] = case if previous is None else _merge(previous, case)
    return results


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty pass/fail sequence in run order."""
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and all(s == FAILED for s in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _stats(identifier: str, history: Sequence[CaseResult | None]) -> TestStats | None:
    """Aggregate one test's per-run results, or ``None`` if never executed."""
    ran = [r for r in history if r is not None and r.status != SKIPPED]
    if not ran:
        return None
    executed = [r.status for r in ran]
    passes = executed.count(PASSED)
    transitions = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    possible = len(executed) - 1
    return TestStats(
        identifier=identifier,
        classification=_classify(executed),
        passes=passes,
        failures=len(executed) - passes,
        skips=sum(1 for r in history if r is not None and r.status == SKIPPED),
        pass_rate=Fraction(passes, len(executed)),
        flakiness=Fraction(transitions, possible) if possible else Fraction(0),
        duration_p95=_p95([r.duration for r in ran if r.duration is not None]),
        history=tuple("missing" if r is None else r.status for r in history),
    )


def _rank_key(stats: TestStats) -> tuple[Fraction, int, str]:
    """Most flaky first, then most failures, then identifier."""
    return (-stats.flakiness, -stats.failures, stats.identifier)


def aggregate_runs(runs: Sequence[dict[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report."""
    identifiers = sorted({identifier for run in runs for identifier in run})
    tests: list[TestStats] = []
    never_executed: list[str] = []
    for identifier in identifiers:
        stats = _stats(identifier, [run.get(identifier) for run in runs])
        if stats is None:
            never_executed.append(identifier)
        else:
            tests.append(stats)
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        never_executed=tuple(never_executed),
    )


def analyze_reports(xml_reports: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest run first) and aggregate them."""
    return aggregate_runs([parse_junit_xml(text) for text in xml_reports])


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON.

    Fractions are rendered exactly as strings, e.g. ``"2/3"`` or ``"1"``.
    """
    payload = {
        "run_count": report.run_count,
        "never_executed": list(report.never_executed),
        "tests": [
            {
                "rank": rank,
                "id": stats.identifier,
                "classification": stats.classification,
                "passes": stats.passes,
                "failures": stats.failures,
                "skips": stats.skips,
                "pass_rate": str(stats.pass_rate),
                "flakiness": str(stats.flakiness),
                "duration_p95": stats.duration_p95,
                "history": list(stats.history),
            }
            for rank, stats in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in rank order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        p95 = "-" if stats.duration_p95 is None else f"{stats.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(stats.identifier)} | {stats.classification} "
            f"| {stats.pass_rate} | {stats.failures} | {stats.flakiness} | {p95} |"
        )
    if report.never_executed:
        names = ", ".join(_md_cell(name) for name in report.never_executed)
        lines += ["", f"Never executed: {names}"]
    return "\n".join(lines) + "\n"
