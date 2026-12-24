"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no entities are ever defined or expanded.

Runs are aggregated oldest first.  Skipped runs, and runs in which a test is
absent, do not count towards its pass rate.  Every test executed at least once
is classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Tests that were only ever skipped are listed separately.  Pass rates and
flakiness (the share of consecutive executed runs whose outcome flipped) are
exact :class:`~fractions.Fraction` values; the duration p95 uses the
nearest-rank method over executed runs.  Reports render to deterministic JSON
and Markdown, ranked by flakiness, then failure count, then identifier.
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
MISSING = "missing"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_STATUS_SEVERITY = {PASSED: 0, SKIPPED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", MISSING: "-"}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one CI run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs.

    ``history`` holds one status per run, oldest first, using
    :data:`MISSING` for runs that did not report the test.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float
    history: tuple[str, ...]


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every test seen across ``run_count`` runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    """Parse a ``time`` attribute in seconds; a missing value counts as zero."""
    if raw is None or not raw.strip():
        return 0.0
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
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    duration = _parse_duration(testcase.get("time"), identifier)
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one run's JUnit XML report into case results in report order.

    The root element must be ``<testsuites>`` or ``<testsuite>``; every
    nested ``<testcase>`` is collected and namespaces are ignored.  A case
    with a ``<failure>`` or ``<error>`` child failed, one with a
    ``<skipped>`` child was skipped, and any other case passed.  Empty suites
    yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the input is empty, declares a DOCTYPE or ENTITY, is
            not well-formed XML, has an unexpected root element, or carries
            an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not xml_text.strip():
        raise ValueError("JUnit XML report is empty")
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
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

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(cases: Sequence[CaseResult]) -> dict[str, CaseResult]:
    """Collapse repeated cases within one run: worst status, summed time."""
    merged: dict[str, CaseResult] = {}
    for case in cases:
        previous = merged.get(case.identifier)
        if previous is None:
            merged[case.identifier] = case
            continue
        status = max(previous.status, case.status, key=_STATUS_SEVERITY.__getitem__)
        merged[case.identifier] = CaseResult(
            identifier=case.identifier,
            status=status,
            duration=previous.duration + case.duration,
        )
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of passed/failed outcomes, oldest first."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _summarize_test(
    identifier: str, results: Sequence[CaseResult | None]
) -> TestFlakiness | None:
    """Aggregate one test's per-run results, or ``None`` if never executed."""
    history = tuple(MISSING if result is None else result.status for result in results)
    executed_results = [
        result for result in results if result is not None and result.status != SKIPPED
    ]
    if not executed_results:
        return None

    executed = [result.status for result in executed_results]
    passed = executed.count(PASSED)
    flips = sum(1 for before, after in zip(executed, executed[1:]) if before != after)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed),
        passed=passed,
        failed=len(executed) - passed,
        skipped=history.count(SKIPPED),
        pass_rate=Fraction(passed, len(executed)),
        flakiness=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_p95([result.duration for result in executed_results]),
        history=history,
    )


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest first, into a ranked report."""
    merged_runs = [_merge_run(run) for run in runs]
    identifiers = sorted({identifier for run in merged_runs for identifier in run})

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in identifiers:
        summary = _summarize_test(identifier, [run.get(identifier) for run in merged_runs])
        if summary is None:
            skipped_only.append(identifier)
        else:
            tests.append(summary)

    tests.sort(key=lambda test: (-test.flakiness, -test.failed, test.identifier))
    return FlakinessReport(
        run_count=len(merged_runs),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def classify_junit_runs(xml_reports: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports, ordered oldest first, and aggregate them."""
    return aggregate_runs([parse_junit_run(report) for report in xml_reports])


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys.

    Exact fractions are emitted as ``"numerator/denominator"`` strings.
    """
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": _fraction_text(test.pass_rate),
                "flakiness": _fraction_text(test.flakiness),
                "duration_p95": test.duration_p95,
                "history": list(test.history),
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranking order."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness "
        "| p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        history = "".join(_HISTORY_SYMBOLS[status] for status in test.history)
        lines.append(
            f"| {rank} | {_markdown_cell(test.identifier)} | {test.classification} "
            f"| {_fraction_text(test.pass_rate)} | {test.failed} "
            f"| {_fraction_text(test.flakiness)} | {test.duration_p95:.3f} "
            f"| `{history}` |"
        )
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- {_markdown_cell(name)}" for name in report.skipped_only)
    return "\n".join(lines) + "\n"
