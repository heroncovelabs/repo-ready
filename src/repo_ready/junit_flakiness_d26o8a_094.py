"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before it
reaches the parser, so entities are never defined or expanded (fail-closed).

Outcomes are aggregated per test across the runs, oldest first.  Skipped runs
are recorded but never count towards the pass rate or the classification:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures;
* ``skipped`` -- the test was never executed (skipped in every run).

Results are ranked by flakiness (outcome flips between consecutive executed
runs), then failure count, then test id, and rendered as sorted JSON or a
Markdown triage table.  Rendering is deterministic for identical input.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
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

CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, NEVER_RUN)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# Higher severity wins when a test appears more than once in a single run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class UnsafeXMLError(ValueError):
    """Raised when a report declares a DOCTYPE or ENTITY."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str | None, ...]  # outcome per run; None when absent
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction | None  # None when never executed
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping of this result."""
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "history": list(self.history),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "flips": self.flips,
            "pass_rate": _format_rate(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing means 0, garbage is an error."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif SKIPPED in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is returned in document order.  A suite with no cases
    yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        UnsafeXMLError: if the document contains a DOCTYPE or ENTITY.
        ValueError: if the document is malformed or not a JUnit report.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise UnsafeXMLError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text.lstrip(_BOM))
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile, or 0.0 for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a test from its executed (non-skipped) outcomes, oldest first."""
    if not executed:
        return NEVER_RUN
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _summarize(test_id: str, runs: Sequence[CaseResult | None]) -> TestFlakiness:
    """Aggregate one test's per-run results into a :class:`TestFlakiness`."""
    observed = [result for result in runs if result is not None]
    executed = [r.outcome for r in observed if r.outcome != SKIPPED]
    passed = executed.count(PASSED)
    flips = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(executed),
        history=tuple(None if r is None else r.outcome for r in runs),
        passed=passed,
        failed=len(executed) - passed,
        skipped=len(observed) - len(executed),
        flips=flips,
        pass_rate=Fraction(passed, len(executed)) if executed else None,
        duration_p95=_p95([r.duration for r in observed]),
    )


def _merge_run(results: Iterable[CaseResult]) -> dict[str, CaseResult]:
    """Index one run by test id, keeping the most severe duplicate outcome."""
    merged: dict[str, CaseResult] = {}
    for result in results:
        current = merged.get(result.test_id)
        if current is None or _SEVERITY[result.outcome] > _SEVERITY[current.outcome]:
            merged[result.test_id] = result
    return merged


def aggregate_runs(runs: Sequence[Iterable[CaseResult]]) -> tuple[TestFlakiness, ...]:
    """Aggregate ordered runs (oldest first) into ranked per-test results.

    Ranking: most flips first, then most failures, then test id ascending.
    """
    indexed = [_merge_run(run) for run in runs]
    test_ids = sorted({test_id for run in indexed for test_id in run})
    results = [_summarize(tid, [run.get(tid) for run in indexed]) for tid in test_ids]
    results.sort(key=lambda r: (-r.flips, -r.failed, r.test_id))
    return tuple(results)


def analyze_reports(xml_texts: Sequence[str]) -> tuple[TestFlakiness, ...]:
    """Parse ordered JUnit XML reports and aggregate them."""
    return aggregate_runs([parse_junit_xml(text) for text in xml_texts])


def _format_rate(rate: Fraction | None) -> str | None:
    """Render an exact pass rate as ``"numerator/denominator"``."""
    if rate is None:
        return None
    return f"{rate.numerator}/{rate.denominator}"


def render_json(results: Sequence[TestFlakiness]) -> str:
    """Render ranked results as deterministic, key-sorted JSON."""
    summary = {name: 0 for name in CLASSIFICATIONS}
    for result in results:
        summary[result.classification] += 1
    payload = {
        "summary": summary,
        "tests": [result.to_dict() for result in results],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(results: Sequence[TestFlakiness]) -> str:
    """Render ranked results as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, r in enumerate(results, start=1):
        rate = "n/a" if r.pass_rate is None else f"{float(r.pass_rate):.2%}"
        lines.append(
            f"| {rank} | {_md_cell(r.test_id)} | {r.classification} | {rate} "
            f"| {r.passed} | {r.failed} | {r.skipped} | {r.flips} | {r.duration_p95:.3f} |"
        )
    if not results:
        lines.append("| - | _no tests_ | - | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"
