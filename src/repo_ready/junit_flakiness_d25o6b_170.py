"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing, so no internal or external entities are ever expanded.
Failure messages and captured output are dropped; only identifiers, outcomes
and durations are kept.

Runs are given oldest first.  For every test, the outcomes of the runs in
which it executed (skips excluded) are classified as:

* ``stable_pass`` -- passed in every executed run;
* ``stable_fail`` -- failed in every executed run;
* ``newly_regressed`` -- passed, then failed in every run since the first
  failure (one pass -> fail transition, ending in failure);
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run they appear in are listed separately
as ``always_skipped``.  The pass rate is the exact fraction
``passes / (passes + failures)`` and the duration p95 uses the nearest-rank
method over the durations of executed runs.  Tests are ranked by flakiness
(the number of pass/fail flips between consecutive executed runs), then
failure count, then identifier.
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
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Severity used to merge repeated cases of one identifier within a run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S"}
_ABSENT_SYMBOL = "-"
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run.

    ``identifier`` is ``classname.name`` (or just ``name`` when no class is
    given); ``duration`` is the ``time`` attribute in seconds, if present.
    """

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flips: int
    duration_p95: float | None
    history: str


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test classifications for a sequence of runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    always_skipped: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float | None:
    """Parse a ``time`` attribute, rejecting non-numeric or negative values."""
    if raw is None or not raw.strip():
        return None
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {identifier!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time for test {identifier!r}")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    duration = _parse_duration(testcase.get("time"), identifier)
    return CaseResult(identifier=identifier, status=status, duration=duration)


def _merge(first: CaseResult, second: CaseResult) -> CaseResult:
    """Merge two cases of one identifier: worst status, longest duration."""
    status = max(first.status, second.status, key=_SEVERITY.__getitem__)
    durations = [d for d in (first.duration, second.duration) if d is not None]
    return CaseResult(
        identifier=first.identifier,
        status=status,
        duration=max(durations) if durations else None,
    )


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one run's JUnit XML report into results sorted by identifier.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is counted and XML namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with a ``<skipped>`` child
    was skipped, and any other case passed.  Repeated identifiers within the
    run are merged, keeping the worst status and the longest duration.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root, or has an invalid
            ``time`` attribute.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _case_result(element)
        previous = results.get(result.identifier)
        results[result.identifier] = (
            result if previous is None else _merge(previous, result)
        )
    return tuple(results[identifier] for identifier in sorted(results))


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` when empty."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact arithmetic
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify the pass/fail outcomes of the runs in which a test executed."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate_test(
    identifier: str, per_run: Sequence[CaseResult | None]
) -> TestFlakiness | None:
    """Aggregate one test across runs; ``None`` if it never executed."""
    present = [result for result in per_run if result is not None]
    executed = [r.status for r in present if r.status != SKIPPED]
    if not executed:
        return None
    passes = executed.count(PASSED)
    failures = executed.count(FAILED)
    flips = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)
    durations = [
        r.duration for r in present if r.status != SKIPPED and r.duration is not None
    ]
    history = "".join(
        _ABSENT_SYMBOL if result is None else _HISTORY_SYMBOLS[result.status]
        for result in per_run
    )
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed),
        passes=passes,
        failures=failures,
        skips=len(present) - len(executed),
        pass_rate=Fraction(passes, len(executed)),
        flips=flips,
        duration_p95=_p95(durations),
        history=history,
    )


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, given oldest first, into a ranked report."""
    by_run = [{result.identifier: result for result in run} for run in runs]
    identifiers = sorted({identifier for run in by_run for identifier in run})

    tests: list[TestFlakiness] = []
    always_skipped: list[str] = []
    for identifier in identifiers:
        aggregated = _aggregate_test(
            identifier, [run.get(identifier) for run in by_run]
        )
        if aggregated is None:
            always_skipped.append(identifier)
        else:
            tests.append(aggregated)
    tests.sort(key=lambda t: (-t.flips, -t.failures, t.identifier))
    return FlakinessReport(
        run_count=len(by_run),
        tests=tuple(tests),
        always_skipped=tuple(always_skipped),
    )


def classify_runs(xml_reports: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports of ordered CI runs (oldest first) and classify."""
    return aggregate_runs([parse_junit_run(report) for report in xml_reports])


def _format_duration(duration: float | None) -> str:
    return "-" if duration is None else f"{duration:.3f}"


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serializable view of ``report`` with tests in rank order."""
    return {
        "run_count": report.run_count,
        "always_skipped": list(report.always_skipped),
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "passes": test.passes,
                "failures": test.failures,
                "skips": test.skips,
                "pass_rate": f"{test.passes}/{test.passes + test.failures}",
                "pass_rate_value": round(float(test.pass_rate), 4),
                "flips": test.flips,
                "duration_p95": test.duration_p95,
                "history": test.history,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic JSON with sorted keys."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in rank order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips "
        "| Skips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
            f"| {test.passes}/{test.passes + test.failures} "
            f"({float(test.pass_rate):.2%}) | {test.failures} | {test.flips} "
            f"| {test.skips} | {_format_duration(test.duration_p95)} "
            f"| `{test.history}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    if report.always_skipped:
        lines.extend(["", "Always skipped:", ""])
        lines.extend(f"- {_escape_cell(name)}" for name in report.always_skipped)
    return "\n".join(lines) + "\n"
