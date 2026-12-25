"""Classify flaky tests across an ordered series of JUnit XML CI runs.

Each run is a JUnit XML report parsed with :mod:`xml.etree.ElementTree`.
Documents containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are
rejected before parsing (fail-closed), so no entity is ever defined or
expanded.  Error messages never echo document content.

Per test, the outcomes of the *executed* runs (passed or failed; skipped and
absent runs are ignored) decide the classification:

* ``stable_pass``: every executed run passed.
* ``stable_fail``: every executed run failed.
* ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition with the latest executed run failing.
* ``flaky``: any other mix of passes and failures.
* ``skipped``: the test was never executed, so it cannot be classified.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs.  Reports are ranked by
outcome transitions, then failure count (both descending), then identifier.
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

_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
# Within one run a duplicated test case keeps its most severe outcome.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class TestResult:
    """One ``<testcase>`` outcome; ``duration`` is ``None`` without ``time``."""

    __test__ = False  # not a pytest test class

    identifier: str
    outcome: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction | None
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping; the pass rate is ``"n/d"``."""
        rate = self.pass_rate
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "history": self.history,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "transitions": self.transitions,
            "pass_rate": None if rate is None else f"{rate.numerator}/{rate.denominator}",
            "duration_p95": self.duration_p95,
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("JUnit testcase has a non-numeric time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("JUnit testcase time must be a finite, non-negative number")
    return value


def _testcase_result(testcase: ET.Element) -> TestResult:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif SKIPPED in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestResult(identifier, outcome, _parse_duration(testcase.get("time")))


def parse_junit_xml(xml_text: str) -> list[TestResult]:
    """Parse one JUnit XML report into its test case results, in report order.

    The root must be ``<testsuites>`` or ``<testsuite>``; suites without test
    cases yield an empty list.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: on DOCTYPE/ENTITY declarations, malformed XML, an
            unexpected root element or an invalid ``time`` attribute.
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
    return [
        _testcase_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    ]


def _merge_run(results: Sequence[TestResult]) -> dict[str, TestResult]:
    """Collapse duplicate identifiers in one run to the most severe outcome."""
    merged: dict[str, TestResult] = {}
    for result in results:
        current = merged.get(result.identifier)
        if current is None or _SEVERITY[result.outcome] > _SEVERITY[current.outcome]:
            merged[result.identifier] = result
    return merged


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, using integer arithmetic for the rank."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _classify(executed: Sequence[str], transitions: int) -> str:
    if not executed:
        return NEVER_RUN
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    if transitions == 1 and executed[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate_test(
    identifier: str, per_run: Sequence[TestResult | None]
) -> TestFlakiness:
    outcomes = [None if result is None else result.outcome for result in per_run]
    executed = [outcome for outcome in outcomes if outcome in (PASSED, FAILED)]
    transitions = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)
    durations = [
        result.duration
        for result in per_run
        if result is not None
        and result.outcome != SKIPPED
        and result.duration is not None
    ]
    passed = executed.count(PASSED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed, transitions),
        history="".join(_HISTORY_CODES[outcome] for outcome in outcomes),
        passed=passed,
        failed=executed.count(FAILED),
        skipped=outcomes.count(SKIPPED),
        transitions=transitions,
        pass_rate=Fraction(passed, len(executed)) if executed else None,
        duration_p95=_p95(durations),
    )


def aggregate_runs(runs: Sequence[Sequence[TestResult]]) -> list[TestFlakiness]:
    """Aggregate parsed runs (oldest first) into a ranked flakiness report.

    A test missing from a run is recorded as ``-`` in its history and, like a
    skipped run, does not count towards its pass rate or classification.
    """
    merged_runs = [_merge_run(results) for results in runs]
    identifiers = sorted({ident for run in merged_runs for ident in run})
    report = [
        _aggregate_test(ident, [run.get(ident) for run in merged_runs])
        for ident in identifiers
    ]
    report.sort(key=lambda entry: (-entry.transitions, -entry.failed, entry.identifier))
    return report


def analyze_junit_runs(xml_texts: Sequence[str]) -> list[TestFlakiness]:
    """Parse JUnit XML reports (oldest first) and aggregate them."""
    return aggregate_runs([parse_junit_xml(text) for text in xml_texts])


def render_json(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as deterministic JSON with sorted keys."""
    return json.dumps(
        {"tests": [entry.to_dict() for entry in report]}, indent=2, sort_keys=True
    ) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | History | Transitions | Failed "
        "| Pass rate | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, entry in enumerate(report, start=1):
        rate = entry.to_dict()["pass_rate"]
        p95 = "n/a" if entry.duration_p95 is None else f"{entry.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(entry.identifier)} | {entry.classification} "
            f"| `{entry.history}` | {entry.transitions} | {entry.failed} "
            f"| {rate or 'n/a'} | {p95} |"
        )
    return "\n".join(lines) + "\n"
