"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML report into per-test outcomes with
durations.  ``classify_runs`` aggregates the outcomes of several runs, given
oldest first, and assigns each test that executed at least once one class:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: the test passed, then failed in every later run
  (executed outcomes look like ``P...PF...F``);
- ``flaky``: any other mix of passes and failures.

Skipped runs, and runs in which a test is absent, do not count towards the
pass rate, the flip rate or the duration p95.  Tests that never executed are
listed separately in :attr:`FlakinessReport.never_executed`.

Pass rates and flip rates are exact :class:`fractions.Fraction` values; the
duration p95 uses the nearest-rank method, so it is always an observed value.
``render_json`` and ``render_markdown`` emit byte-for-byte deterministic
triage reports ranked by flip rate, then failure count, then test identifier.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing, so no
entity is ever defined or expanded.  Failure messages and captured output are
dropped so secrets printed by tests do not leak into the reports.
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
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Matched anywhere in the document, so a declaration can never slip through.
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
# Merge priority when a test appears several times in one run.
_STATUS_RANK = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_REGRESSION_RE = re.compile(r"P+F+")
_P95 = Fraction(95, 100)


@dataclass(frozen=True)
class TestResult:
    """The outcome of one test case in one run; ``duration`` is in seconds."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float
    history: str


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]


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
        value = float(raw.replace(",", ""))
    except ValueError:
        raise ValueError("JUnit testcase has a non-numeric time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("JUnit testcase time must be a finite, non-negative number")
    return value


def _testcase_result(testcase: ET.Element) -> TestResult:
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
    return TestResult(identifier, status, _parse_duration(testcase.get("time")))


def _merge(first: TestResult, second: TestResult) -> TestResult:
    """Combine repeated entries of a test in one run: any failure wins."""
    status = max(first.status, second.status, key=_STATUS_RANK.__getitem__)
    return TestResult(first.identifier, status, max(first.duration, second.duration))


def parse_junit_run(xml_text: str) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into per-test results sorted by identifier.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is counted and XML namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with a ``<skipped>`` child
    was skipped, and any other case passed.  A test reported several times in
    the same run is merged into one result (failure beats pass beats skip,
    with the longest duration).  Empty input yields no results.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root element or an invalid
            ``time`` attribute.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DECLARATION_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, TestResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        result = _testcase_result(element)
        previous = results.get(result.identifier)
        results[result.identifier] = result if previous is None else _merge(previous, result)
    return tuple(results[identifier] for identifier in sorted(results))


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    rank = math.ceil(_P95 * len(ordered))
    return ordered[rank - 1]


def _classify(executed: str) -> str:
    """Classify a non-empty string of executed outcomes (``P``/``F``)."""
    if "F" not in executed:
        return STABLE_PASS
    if "P" not in executed:
        return STABLE_FAIL
    if _REGRESSION_RE.fullmatch(executed):
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, outcomes: Sequence[TestResult | None]) -> TestFlakiness:
    """Aggregate one test's per-run outcomes (``None`` when absent)."""
    history = "".join(
        _HISTORY_CODES[None if result is None else result.status] for result in outcomes
    )
    executed = history.replace("S", "").replace("-", "")
    durations = [
        result.duration
        for result in outcomes
        if result is not None and result.status != SKIPPED
    ]
    flips = sum(1 for before, after in zip(executed, executed[1:]) if before != after)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed),
        passed=executed.count("P"),
        failed=executed.count("F"),
        skipped=history.count("S"),
        pass_rate=Fraction(executed.count("P"), len(executed)),
        flip_rate=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_p95(durations),
        history=history,
    )


def _rank_key(test: TestFlakiness) -> tuple[Fraction, int, str]:
    return (-test.flip_rate, -test.failed, test.identifier)


def classify_runs(runs: Sequence[Sequence[TestResult]]) -> FlakinessReport:
    """Aggregate per-run results, ordered oldest first, into a ranked report.

    Each run is a sequence of :class:`TestResult` with unique identifiers,
    as returned by :func:`parse_junit_run`.
    """
    by_run = [{result.identifier: result for result in run} for run in runs]
    identifiers = sorted({identifier for run in by_run for identifier in run})

    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier in identifiers:
        outcomes = [run.get(identifier) for run in by_run]
        if all(result is None or result.status == SKIPPED for result in outcomes):
            never_executed.append(identifier)
        else:
            tests.append(_aggregate(identifier, outcomes))
    return FlakinessReport(
        run_count=len(by_run),
        tests=tuple(sorted(tests, key=_rank_key)),
        never_executed=tuple(never_executed),
    )


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports, ordered oldest first, and classify them."""
    return classify_runs([parse_junit_run(text) for text in xml_texts])


def _format_rate(rate: Fraction) -> str:
    """Format an exact rate as a fixed six-decimal string."""
    return f"{float(rate):.6f}"


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serialisable view of ``report``.

    Rates are given both as exact ``numerator/denominator`` strings and as
    fixed six-decimal strings, so no float formatting can vary between runs.
    """
    return {
        "run_count": report.run_count,
        "never_executed": list(report.never_executed),
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": _format_rate(test.pass_rate),
                "pass_rate_exact": f"{test.pass_rate.numerator}/{test.pass_rate.denominator}",
                "flip_rate": _format_rate(test.flip_rate),
                "flip_rate_exact": f"{test.flip_rate.numerator}/{test.flip_rate.denominator}",
                "duration_p95": test.duration_p95,
                "history": test.history,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in rank order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped "
        "| Flip rate | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
            f"| {float(test.pass_rate):.2%} | {test.passed} | {test.failed} "
            f"| {test.skipped} | {float(test.flip_rate):.2%} "
            f"| {test.duration_p95:.3f} | `{test.history}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | | | | | | | | |")
    if report.never_executed:
        lines += ["", "Never executed (skipped or absent in every run):", ""]
        lines += [f"- {_escape_cell(identifier)}" for identifier in report.never_executed]
    return "\n".join(lines) + "\n"
