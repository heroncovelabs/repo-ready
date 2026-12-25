"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no entities are ever defined or expanded.

Outcomes are aggregated per test identifier (``classname.name``) across the
runs, oldest first.  Skipped executions are excluded from pass rates and
classification; tests that were never executed are reported separately as
``skipped_only``.  Every executed test gets exactly one classification:

* ``stable_pass`` - passed in every executed run;
* ``stable_fail`` - failed in every executed run;
* ``newly_regressed`` - passed, then failed in every later run (``P..PF..F``);
* ``flaky`` - any other mix, i.e. it recovered after a failure.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs.  Reports are ranked by
flakiness (status flips per consecutive executed pair), then failure count,
then identifier, so output is fully deterministic.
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
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S"}
_STATUS_RANK = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case within a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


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
    flip_rate: Fraction
    duration_p95: float
    history: str


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests (ranked) plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing means zero, invalid is an error."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _testcase_result(testcase: ET.Element) -> TestResult:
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
    return TestResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one run's JUnit XML report into per-test results.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected.  A test reported more than once in the same
    run (e.g. reruns) is merged: failed beats passed beats skipped, and the
    longest duration is kept.  Results are sorted by identifier.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is malformed, has an unexpected root, or an invalid ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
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

    merged: dict[str, TestResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _testcase_result(element)
        previous = merged.get(result.identifier)
        if previous is not None:
            status = max(previous.status, result.status, key=_STATUS_RANK.__getitem__)
            duration = max(previous.duration, result.duration)
            result = TestResult(result.identifier, status, duration)
        merged[result.identifier] = result
    return tuple(merged[key] for key in sorted(merged))


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed (passed/failed) statuses."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, outcomes: Sequence[TestResult | None]) -> TestFlakiness:
    """Aggregate one executed test's per-run outcomes, oldest run first."""
    present = [outcome for outcome in outcomes if outcome is not None]
    executed = [outcome for outcome in present if outcome.status != SKIPPED]
    statuses = [outcome.status for outcome in executed]
    passes = statuses.count(PASSED)
    flips = sum(1 for before, after in zip(statuses, statuses[1:]) if before != after)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(statuses),
        passes=passes,
        failures=len(statuses) - passes,
        skips=len(present) - len(executed),
        pass_rate=Fraction(passes, len(statuses)),
        flip_rate=Fraction(flips, max(len(statuses) - 1, 1)),
        duration_p95=_p95([outcome.duration for outcome in executed]),
        history="".join(
            "-" if outcome is None else _HISTORY_CODES[outcome.status]
            for outcome in outcomes
        ),
    )


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate per-run results (oldest run first) into a ranked report."""
    by_run = [{result.identifier: result for result in run} for run in runs]
    identifiers = sorted({key for run in by_run for key in run})

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in identifiers:
        outcomes = [run.get(identifier) for run in by_run]
        if all(outcome is None or outcome.status == SKIPPED for outcome in outcomes):
            skipped_only.append(identifier)
        else:
            tests.append(_aggregate(identifier, outcomes))

    tests.sort(key=lambda test: (-test.flip_rate, -test.failures, test.identifier))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def analyze_junit_runs(xml_reports: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest run first) and classify every test."""
    return classify_runs([parse_junit_run(text) for text in xml_reports])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "classification": test.classification,
                "duration_p95": test.duration_p95,
                "failures": test.failures,
                "flip_rate": float(test.flip_rate),
                "history": test.history,
                "id": test.identifier,
                "pass_rate": float(test.pass_rate),
                "passes": test.passes,
                "skips": test.skips,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a ranked Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flip rate "
        "| p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_md_cell(test.identifier)}` | {test.classification} "
            f"| {float(test.pass_rate):.2%} | {test.failures} "
            f"| {float(test.flip_rate):.2f} | {test.duration_p95:.3f} "
            f"| `{test.history}` |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- `{_md_cell(identifier)}`" for identifier in report.skipped_only]
    return "\n".join(lines) + "\n"
