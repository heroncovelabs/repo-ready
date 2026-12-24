"""Multi-run JUnit XML parser and deterministic flaky-test classifier.

``parse_junit_xml`` turns one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) into a ``TestRun``. Documents containing a DOCTYPE or ENTITY
declaration are rejected by an expat pre-scan that aborts at the declaration,
so entity-expansion payloads are never expanded or turned into a tree.

``classify_runs`` aggregates runs ordered oldest to newest. Skipped and missing
results are ignored for classification; the executed outcomes decide:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed (failure or error);
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures.

Tests that never executed are reported separately as skipped-only. Results are
ranked by outcome transitions (flakiness), then failure count, then test id.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from xml.parsers import expat

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
MISSING = "missing"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

# When a test id appears more than once in a run, the highest-ranked outcome wins.
_OUTCOME_RANK = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", MISSING: "-"}


class JUnitParseError(ValueError):
    """Raised when a JUnit report is malformed or contains forbidden declarations."""


@dataclass(frozen=True)
class TestCaseResult:
    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestRun:
    run_id: str
    cases: dict[str, TestCaseResult]


@dataclass(frozen=True)
class TestFlakiness:
    test_id: str
    classification: str
    history: tuple[str, ...]
    pass_count: int
    fail_count: int
    skip_count: int
    pass_rate: Fraction
    transitions: int
    duration_p95: float

    @property
    def executed_count(self) -> int:
        return self.pass_count + self.fail_count


@dataclass(frozen=True)
class FlakinessReport:
    run_ids: tuple[str, ...]
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(source: str | bytes, run_id: str) -> TestRun:
    """Parse one JUnit XML document into a ``TestRun``, failing closed."""
    _reject_declarations(source, run_id)
    try:
        root = ET.fromstring(source)
    except ET.ParseError as exc:
        raise JUnitParseError(f"{run_id}: malformed XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"{run_id}: unexpected root element <{root.tag}>")

    cases: dict[str, TestCaseResult] = {}
    for element in root.iter("testcase"):
        case = _parse_testcase(element, run_id)
        previous = cases.get(case.test_id)
        if previous is None or _OUTCOME_RANK[case.outcome] > _OUTCOME_RANK[previous.outcome]:
            cases[case.test_id] = case
    return TestRun(run_id=run_id, cases=cases)


def _reject_declarations(source: str | bytes, run_id: str) -> None:
    """Pre-scan with expat, aborting at the first DOCTYPE or ENTITY declaration.

    Expat decodes the document exactly as ElementTree will (including UTF-16
    auto-detection), and the handlers fire before any entity is expanded.
    """

    def forbid(*_: object) -> None:
        raise JUnitParseError(f"{run_id}: DOCTYPE/ENTITY declarations are not allowed")

    scanner = expat.ParserCreate()
    scanner.StartDoctypeDeclHandler = forbid
    scanner.EntityDeclHandler = forbid
    try:
        scanner.Parse(source, True)
    except expat.ExpatError as exc:
        raise JUnitParseError(f"{run_id}: malformed XML: {exc}") from exc


def _parse_testcase(element: ET.Element, run_id: str) -> TestCaseResult:
    name = element.get("name")
    if not name:
        raise JUnitParseError(f"{run_id}: <testcase> without a name")
    classname = element.get("classname")
    test_id = f"{classname}::{name}" if classname else name
    try:
        duration = float(element.get("time") or 0)
    except ValueError as exc:
        raise JUnitParseError(f"{run_id}: invalid time for {test_id}") from exc
    if element.find("failure") is not None or element.find("error") is not None:
        outcome = FAILED
    elif element.find("skipped") is not None:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestCaseResult(test_id=test_id, outcome=outcome, duration=duration)


def classify_runs(runs: Sequence[TestRun]) -> FlakinessReport:
    """Aggregate runs (oldest first) and return a ranked flakiness report."""
    test_ids = sorted({test_id for run in runs for test_id in run.cases})
    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for test_id in test_ids:
        results = [run.cases.get(test_id) for run in runs]
        history = tuple(MISSING if r is None else r.outcome for r in results)
        executed = [r for r in results if r is not None and r.outcome != SKIPPED]
        if not executed:
            skipped_only.append(test_id)
            continue
        outcomes = [r.outcome for r in executed]
        pass_count = outcomes.count(PASSED)
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(outcomes),
                history=history,
                pass_count=pass_count,
                fail_count=len(outcomes) - pass_count,
                skip_count=history.count(SKIPPED),
                pass_rate=Fraction(pass_count, len(outcomes)),
                transitions=sum(a != b for a, b in zip(outcomes, outcomes[1:])),
                duration_p95=_p95([r.duration for r in executed]),
            )
        )
    tests.sort(key=lambda t: (-t.transitions, -t.fail_count, t.test_id))
    return FlakinessReport(
        run_ids=tuple(run.run_id for run in runs),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def _classify(outcomes: Sequence[str]) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)
    return ordered[rank - 1]


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    return {
        "runs": list(report.run_ids),
        "tests": [
            {
                "rank": rank,
                "test_id": t.test_id,
                "classification": t.classification,
                "pass_rate": round(float(t.pass_rate), 4),
                "pass_count": t.pass_count,
                "fail_count": t.fail_count,
                "skip_count": t.skip_count,
                "executed_count": t.executed_count,
                "transitions": t.transitions,
                "duration_p95": round(t.duration_p95, 6),
                "history": list(t.history),
            }
            for rank, t in enumerate(report.tests, start=1)
        ],
        "skipped_only": list(report.skipped_only),
    }


def render_json(report: FlakinessReport) -> str:
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed (oldest first): {len(report.run_ids)}",
        "",
    ]
    if report.tests:
        lines += [
            "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) | History |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for rank, t in enumerate(report.tests, start=1):
            history = " ".join(_HISTORY_SYMBOLS[outcome] for outcome in t.history)
            lines.append(
                f"| {rank} | `{_escape_cell(t.test_id)}` | {t.classification} "
                f"| {float(t.pass_rate):.2%} ({t.pass_count}/{t.executed_count}) "
                f"| {t.fail_count} | {t.transitions} | {t.duration_p95:.3f} | {history} |"
            )
    else:
        lines.append("No executed tests found.")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- `{_escape_cell(test_id)}`" for test_id in report.skipped_only]
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")
