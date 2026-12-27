"""Classify flaky tests from JUnit XML reports collected over several CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree` into a
:class:`RunResult`.  Documents containing a ``<!DOCTYPE`` or ``<!ENTITY``
declaration anywhere are rejected before parsing (fail-closed), so no entity is
ever defined or expanded.

:func:`classify_runs` aggregates runs given oldest first.  Skipped executions
are ignored for classification; of the remaining outcomes a test is

* ``stable_pass`` when every execution passed,
* ``stable_fail`` when every execution failed,
* ``newly_regressed`` when it passed and then failed in every later execution
  (exactly one pass-to-fail transition, ending in failure),
* ``flaky`` for any other mix of passes and failures.

Tests that were skipped in every run they appear in are listed separately.
Pass rates are exact :class:`~fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed (non-skipped) runs.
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
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Worse outcomes win when a test case is reported more than once in a run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


class JUnitFlakinessError(ValueError):
    """Raised when a JUnit report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class RunResult:
    """All test case outcomes of one CI run, keyed by identifier."""

    run_id: str
    cases: dict[str, CaseResult]


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history and classification of one test across runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str | None, ...]
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "history": _history_string(self.history),
            "identifier": self.identifier,
            "pass_rate": str(self.pass_rate),
            "passes": self.passes,
            "skips": self.skips,
            "transitions": self.transitions,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test plus never-run tests."""

    run_ids: tuple[str, ...]
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]

    def counts(self) -> dict[str, int]:
        counts = dict.fromkeys(CLASSIFICATIONS, 0)
        for test in self.tests:
            counts[test.classification] += 1
        return counts


def parse_junit_run(document: str | bytes, run_id: str) -> RunResult:
    """Parse one JUnit XML report into a :class:`RunResult`.

    Raises :class:`JUnitFlakinessError` for DOCTYPE/ENTITY declarations,
    malformed XML, an unexpected root element or an invalid ``time``.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitFlakinessError("JUnit report must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECLARATION_RE.search(document):
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise JUnitFlakinessError(f"unexpected root element <{root.tag}>")

    cases: dict[str, CaseResult] = {}
    for element in root.iter("testcase"):
        case = _parse_case(element)
        previous = cases.get(case.identifier)
        if previous is not None:
            status = max(previous.status, case.status, key=_SEVERITY.__getitem__)
            case = CaseResult(
                case.identifier, status, previous.duration + case.duration
            )
        cases[case.identifier] = case
    return RunResult(run_id=run_id, cases=cases)


def _parse_case(element: ET.Element) -> CaseResult:
    name = element.get("name", "").strip()
    if not name:
        raise JUnitFlakinessError("testcase without a name")
    classname = element.get("classname", "").strip()
    identifier = f"{classname}.{name}" if classname else name

    child_tags = {child.tag for child in element}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _parse_duration(element.get("time")))


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError as exc:
        raise JUnitFlakinessError(f"invalid testcase time {raw!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitFlakinessError(f"invalid testcase time {raw!r}")
    return duration


def classify_runs(runs: Sequence[RunResult]) -> FlakinessReport:
    """Aggregate runs (oldest first) into a ranked :class:`FlakinessReport`.

    Tests are ranked by transitions, then failures (both descending), then
    identifier.
    """
    identifiers = sorted({name for run in runs for name in run.cases})
    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in identifiers:
        results = [run.cases.get(identifier) for run in runs]
        history = tuple(case.status if case else None for case in results)
        executed = [case for case in results if case and case.status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        outcomes = [case.status for case in executed]
        passes = outcomes.count(PASSED)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(outcomes),
                history=history,
                passes=passes,
                failures=len(outcomes) - passes,
                skips=history.count(SKIPPED),
                transitions=_count_transitions(outcomes),
                pass_rate=Fraction(passes, len(outcomes)),
                duration_p95=_p95([case.duration for case in executed]),
            )
        )
    tests.sort(key=lambda test: (-test.transitions, -test.failures, test.identifier))
    return FlakinessReport(
        run_ids=tuple(run.run_id for run in runs),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def _classify(outcomes: list[str]) -> str:
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    if outcomes[-1] == FAILED and _count_transitions(outcomes) == 1:
        return NEWLY_REGRESSED
    return FLAKY


def _count_transitions(outcomes: list[str]) -> int:
    return sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _history_string(history: tuple[str | None, ...]) -> str:
    return "".join(_HISTORY_SYMBOLS[status] for status in history)


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "counts": report.counts(),
        "runs": list(report.run_ids),
        "skipped_only": list(report.skipped_only),
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranked order."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs (oldest first): {', '.join(report.run_ids) or 'none'}",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Transitions "
        "| p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
            f"| {test.pass_rate} ({float(test.pass_rate):.2%}) | {test.failures} "
            f"| {test.transitions} | {test.duration_p95:.3f} "
            f"| `{_history_string(test.history)}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- {_escape_cell(name)}" for name in report.skipped_only)
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
