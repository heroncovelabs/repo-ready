"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no entity is ever defined or expanded.

Runs are given oldest first.  For every test, only runs in which it actually
executed (passed or failed) count towards its classification:

* ``stable_pass`` - every executed run passed.
* ``stable_fail`` - every executed run failed.
* ``newly_regressed`` - one or more passes followed only by failures up to
  the latest run (``PPPF``, ``PPFF``).
* ``flaky`` - any other mix of passes and failures (``PFP``, ``FP``).

Tests that never executed (skipped or absent in every run) are listed
separately rather than classified.  Pass rates are exact fractions and the
duration p95 uses the nearest-rank method over executed runs.  Reports are
ranked by flakiness (the share of consecutive executed runs whose outcome
flipped), then failure count, then test id, so output is deterministic.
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# The higher-ranked outcome wins when a test id repeats within one report.
_OUTCOME_PRECEDENCE = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "."}
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome and duration (seconds) of one test case in one run."""

    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float
    history: str

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures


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
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise JUnitParseError("testcase time is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise JUnitParseError("testcase time must be a finite, non-negative number")
    return value


def _case_result(testcase: ET.Element) -> tuple[str, CaseResult]:
    name = (testcase.get("name") or "").strip()
    if not name:
        raise JUnitParseError("testcase is missing a name")
    classname = (testcase.get("classname") or "").strip()
    test_id = f"{classname}.{name}" if classname else name

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif child_tags & _SKIPPED_TAGS:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return test_id, CaseResult(outcome, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_data: str | bytes) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into ``{test_id: CaseResult}``.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected.  When a test id repeats within the report,
    the worst outcome wins (failed over passed over skipped) and the longest
    duration is kept.

    Raises:
        JUnitParseError: if the document declares a DOCTYPE or ENTITY, is
            not UTF-8, is not well-formed, or is not a JUnit report.
    """
    if isinstance(xml_data, bytes):
        try:
            text = xml_data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from None
    else:
        text = xml_data
    if _FORBIDDEN_DECL_RE.search(text):
        raise JUnitParseError("JUnit XML with DOCTYPE/ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise JUnitParseError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise JUnitParseError("root element must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        test_id, result = _case_result(element)
        previous = results.get(test_id)
        if previous is not None:
            outcome = max(
                previous.outcome, result.outcome, key=_OUTCOME_PRECEDENCE.__getitem__
            )
            result = CaseResult(outcome, max(previous.duration, result.duration))
        results[test_id] = result
    return results


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a non-empty, oldest-first sequence of passed/failed outcomes."""
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if all(outcome == FAILED for outcome in outcomes[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(test_id: str, results: Sequence[CaseResult | None]) -> TestFlakiness:
    executed = [r for r in results if r is not None and r.outcome != SKIPPED]
    outcomes = [r.outcome for r in executed]
    flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    passes = outcomes.count(PASSED)
    transitions = len(outcomes) - 1
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(outcomes),
        passes=passes,
        failures=outcomes.count(FAILED),
        skips=sum(1 for r in results if r is not None and r.outcome == SKIPPED),
        flips=flips,
        pass_rate=Fraction(passes, len(outcomes)),
        flakiness=Fraction(flips, transitions) if transitions else Fraction(0),
        duration_p95=_p95([r.duration for r in executed]),
        history="".join(
            _HISTORY_SYMBOLS[r.outcome if r is not None else None] for r in results
        ),
    )


def classify_runs(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked :class:`FlakinessReport`."""
    test_ids = sorted({test_id for run in runs for test_id in run})
    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in runs]
        if all(r is None or r.outcome == SKIPPED for r in results):
            never_executed.append(test_id)
        else:
            tests.append(_aggregate(test_id, results))
    tests.sort(key=lambda t: (-t.flakiness, -t.failures, t.test_id))
    return FlakinessReport(
        run_count=len(runs), tests=tuple(tests), never_executed=tuple(never_executed)
    )


def analyze_junit_runs(reports: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest first) and classify every test."""
    return classify_runs([parse_junit_xml(report) for report in reports])


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys."""
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "rank": rank,
                "test_id": t.test_id,
                "classification": t.classification,
                "passes": t.passes,
                "failures": t.failures,
                "skips": t.skips,
                "executed": t.executed,
                "flips": t.flips,
                "pass_rate": _format_fraction(t.pass_rate),
                "flakiness": _format_fraction(t.flakiness),
                "duration_p95": t.duration_p95,
                "history": t.history,
            }
            for rank, t in enumerate(report.tests, start=1)
        ],
        "never_executed": list(report.never_executed),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in rank order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_md_cell(t.test_id)}` | {t.classification} "
            f"| {t.passes}/{t.executed} ({float(t.pass_rate):.2%}) | {t.failures} "
            f"| {t.flips} | {t.duration_p95:.3f} | `{t.history}` |"
        )
    if report.never_executed:
        lines += ["", "Never executed (skipped or absent in every run):", ""]
        lines += [f"- `{_md_cell(test_id)}`" for test_id in report.never_executed]
    return "\n".join(lines) + "\n"
