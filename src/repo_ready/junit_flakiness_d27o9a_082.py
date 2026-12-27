"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML document into a mapping of test
identifier to :class:`CaseResult`.  Documents are parsed with
:mod:`xml.etree.ElementTree`; any ``<!DOCTYPE`` or ``<!ENTITY`` declaration
anywhere in the input is rejected before parsing, so entities are never
defined or expanded.

``classify_runs`` aggregates the runs, given oldest first, per test.  Skipped
outcomes and runs where a test is absent do not count as executions.  From the
executed outcomes in run order each test is classified as:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed by a failing tail that
  reaches the latest execution (exactly one pass-to-fail transition);
- ``flaky``: any other mix of passes and failures.

Tests that were never executed are listed separately as ``skipped_only``.
Pass rates and flip rates are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method over executed durations.

``render_json`` and ``render_markdown`` emit deterministic triage output with
tests ranked by flip rate, then failure count, then identifier.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Worst outcome wins when one run reports the same test more than once.
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class CaseResult:
    """The outcome and duration in seconds of one test case in one run."""

    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict; fractions are rendered as ``"n/d"``."""
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "outcomes": list(self.outcomes),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": _fraction_text(self.pass_rate),
            "flip_rate": _fraction_text(self.flip_rate),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict of the whole report."""
        counts = {name: 0 for name in CLASSIFICATIONS}
        for test in self.tests:
            counts[test.classification] += 1
        return {
            "run_count": self.run_count,
            "summary": counts,
            "tests": [test.to_dict() for test in self.tests],
            "skipped_only": list(self.skipped_only),
        }


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, test_id: str) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {test_id!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time for test {test_id!r}")
    return duration


def _case_result(testcase: ET.Element) -> tuple[str, CaseResult]:
    name = (testcase.get("name") or "").strip()
    if not name:
        raise ValueError("JUnit testcase without a name")
    classname = (testcase.get("classname") or "").strip()
    test_id = f"{classname}.{name}" if classname else name

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return test_id, CaseResult(status, _parse_duration(testcase.get("time"), test_id))


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into ``{test_id: CaseResult}``.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with ``<skipped>`` was
    skipped, any other passed.  If a run repeats a test id, the worst outcome
    is kept together with the longest duration.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: on DOCTYPE/ENTITY declarations, malformed XML, an
            unexpected root element, unnamed test cases or invalid times.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        test_id, result = _case_result(element)
        previous = results.get(test_id)
        if previous is not None:
            status = max(previous.status, result.status, key=_STATUS_SEVERITY.__getitem__)
            result = CaseResult(status, max(previous.duration, result.duration))
        results[test_id] = result
    return results


def duration_p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile, or ``0.0`` for no durations."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # exact ceil(0.95 * n)
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(test_id: str, history: Sequence[CaseResult]) -> TestFlakiness:
    executed = [result for result in history if result.status != SKIPPED]
    statuses = [result.status for result in executed]
    passes = statuses.count(PASSED)
    flips = sum(1 for before, after in zip(statuses, statuses[1:]) if before != after)
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(statuses),
        outcomes=tuple(result.status for result in history),
        passes=passes,
        failures=len(statuses) - passes,
        skips=len(history) - len(executed),
        flips=flips,
        pass_rate=Fraction(passes, len(statuses)),
        flip_rate=Fraction(flips, len(statuses) - 1) if len(statuses) > 1 else Fraction(0),
        duration_p95=duration_p95([result.duration for result in executed]),
    )


def classify_runs(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest first, into a ranked report."""
    histories: dict[str, list[CaseResult]] = {}
    for run in runs:
        for test_id, result in run.items():
            histories.setdefault(test_id, []).append(result)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id in sorted(histories):
        history = histories[test_id]
        if all(result.status == SKIPPED for result in history):
            skipped_only.append(test_id)
        else:
            tests.append(_aggregate(test_id, history))
    tests.sort(key=lambda test: (-test.flip_rate, -test.failures, test.test_id))
    return FlakinessReport(len(runs), tuple(tests), tuple(skipped_only))


def analyze_junit_runs(xml_texts: Iterable[str]) -> FlakinessReport:
    """Parse JUnit XML reports, ordered oldest first, and classify them."""
    return classify_runs([parse_junit_run(text) for text in xml_texts])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"# Test flakiness triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flip rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(test.test_id)} | {test.classification} "
            f"| {_fraction_text(test.pass_rate)} | {test.failures} "
            f"| {_fraction_text(test.flip_rate)} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- {_md_cell(test_id)}" for test_id in report.skipped_only)
    return "\n".join(lines) + "\n"
