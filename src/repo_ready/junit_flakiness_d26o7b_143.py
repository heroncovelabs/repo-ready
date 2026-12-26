"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

:func:`parse_junit_xml` turns one JUnit XML document (``<testsuites>`` or a
bare ``<testsuite>``) into ordered :class:`CaseResult` records, using
:mod:`xml.etree.ElementTree`.  Documents declaring a ``<!DOCTYPE>`` are rejected
fail-closed before the tree is built: a pre-scan with :mod:`xml.parsers.expat`
raises on any document type declaration, so no entity is ever defined or
expanded.

:func:`aggregate_runs` folds an ordered sequence of CI runs into one
:class:`TestHistory` per test identifier.  :func:`classify` labels each history:

* ``stable_pass``  - executed and passed in every executed run.
* ``stable_fail``  - executed and failed in every executed run.
* ``newly_regressed`` - passed in the leading executed runs, then failed in
  every later executed run (exactly one pass-to-fail transition, no recovery).
* ``flaky``        - any other mix of outcomes across executed runs.

Skipped outcomes are not executions: they do not count towards pass rates,
durations or transitions.  A test skipped in every run is not classified and is
reported only as ``skipped_only`` in the summary.

Pass rates are exact ``passed / executed`` ratios, reported as floats.  The
duration p95 uses the nearest-rank method on the durations of executed runs.
Reports are sorted and serialised deterministically (JSON with sorted keys, and
Markdown tables ranked by flakiness, then failure count, then identifier).
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat
from collections.abc import Sequence
from dataclasses import dataclass, field

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})


@dataclass(frozen=True)
class CaseResult:
    """One test case outcome from one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration_s: float


@dataclass(frozen=True)
class TestHistory:
    """All outcomes of one test identifier across ordered runs.

    ``statuses`` holds one entry per run in run order, with ``None`` for runs
    where the test did not appear.  ``durations_s`` holds the durations of the
    executed (passed or failed) runs in run order.
    """

    identifier: str
    statuses: tuple[str | None, ...]
    durations_s: tuple[float, ...]

    @property
    def executed_statuses(self) -> tuple[str, ...]:
        return tuple(s for s in self.statuses if s in (PASSED, FAILED))

    @property
    def passed(self) -> int:
        return sum(1 for s in self.executed_statuses if s == PASSED)

    @property
    def failed(self) -> int:
        return sum(1 for s in self.executed_statuses if s == FAILED)

    @property
    def skipped(self) -> int:
        return sum(1 for s in self.statuses if s == SKIPPED)

    @property
    def executed(self) -> int:
        return self.passed + self.failed


@dataclass(frozen=True)
class TestTriage:
    """Classified and ranked result for one test identifier."""

    __test__ = False  # not a pytest test class

    rank: int
    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    duration_p95_s: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked triage for all classified tests plus summary counts."""

    __test__ = False  # not a pytest test class

    runs: int
    tests: tuple[TestTriage, ...]
    skipped_only: tuple[str, ...] = field(default_factory=tuple)

    def counts(self) -> dict[str, int]:
        result = {name: 0 for name in CLASSIFICATIONS}
        for test in self.tests:
            result[test.classification] += 1
        return result


def _reject_doctype(data: bytes) -> None:
    """Fail closed if the document declares a DOCTYPE (and so any entity)."""

    def _refuse(*_args: object) -> None:
        raise ValueError("JUnit XML with a DOCTYPE declaration is rejected")

    scanner = expat.ParserCreate()
    scanner.StartDoctypeDeclHandler = _refuse
    scanner.EntityDeclHandler = _refuse
    try:
        scanner.Parse(data, True)
    except expat.ExpatError as exc:
        raise ValueError(f"malformed JUnit XML: {exc}") from exc


def _parse_duration(raw: str | None, identifier: str) -> float:
    if raw is None or raw.strip() == "":
        return 0.0
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"invalid time for {identifier!r}: {raw!r}") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"time for {identifier!r} must be finite and >= 0")
    return value


def parse_junit_xml(data: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into case outcomes in document order.

    Raises:
        ValueError: if the document has a DOCTYPE/entity declaration, is not
            well-formed, has an unexpected root element, or has a bad test
            case name or time.
    """
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    _reject_doctype(raw)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in _ROOT_TAGS:
        raise ValueError(f"unexpected JUnit root element: {root.tag!r}")

    results: list[CaseResult] = []
    for case in root.iter("testcase"):
        name = case.get("name")
        if not name:
            raise ValueError("testcase without a name")
        classname = case.get("classname")
        identifier = f"{classname}.{name}" if classname else name
        children = {child.tag for child in case}
        if children & _FAILURE_TAGS:
            status = FAILED
        elif SKIPPED in children:
            status = SKIPPED
        else:
            status = PASSED
        results.append(
            CaseResult(identifier, status, _parse_duration(case.get("time"), identifier))
        )
    return tuple(results)


def _merge_status(a: str, b: str) -> str:
    """Within one run, a test with repeated cases fails if any case failed."""
    order = {SKIPPED: 0, PASSED: 1, FAILED: 2}
    return a if order[a] >= order[b] else b


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> tuple[TestHistory, ...]:
    """Fold ordered runs into one history per identifier, sorted by identifier.

    Repeated identifiers within one run are merged: the run status is the worst
    of the case statuses and the run duration is their sum.
    """
    run_count = len(runs)
    per_run: list[dict[str, tuple[str, float]]] = []
    for run in runs:
        merged: dict[str, tuple[str, float]] = {}
        for case in run:
            if case.identifier in merged:
                status, duration = merged[case.identifier]
                merged[case.identifier] = (
                    _merge_status(status, case.status),
                    duration + case.duration_s,
                )
            else:
                merged[case.identifier] = (case.status, case.duration_s)
        per_run.append(merged)

    identifiers = sorted({ident for run in per_run for ident in run})
    histories = []
    for ident in identifiers:
        statuses: list[str | None] = []
        durations: list[float] = []
        for index in range(run_count):
            entry = per_run[index].get(ident)
            if entry is None:
                statuses.append(None)
                continue
            status, duration = entry
            statuses.append(status)
            if status in (PASSED, FAILED):
                durations.append(duration)
        histories.append(TestHistory(ident, tuple(statuses), tuple(durations)))
    return tuple(histories)


def classify(history: TestHistory) -> str | None:
    """Return the classification of a history, or ``None`` if never executed."""
    executed = history.executed_statuses
    if not executed:
        return None
    if all(s == PASSED for s in executed):
        return STABLE_PASS
    if all(s == FAILED for s in executed):
        return STABLE_FAIL
    transitions = [
        (a, b) for a, b in zip(executed, executed[1:]) if a != b
    ]
    if len(transitions) == 1 and transitions[0] == (PASSED, FAILED):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for an empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _flakiness(history: TestHistory) -> float:
    """Status changes between consecutive executed runs, as a fraction."""
    executed = history.executed_statuses
    if len(executed) < 2:
        return 0.0
    changes = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    return changes / (len(executed) - 1)


def build_report(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate, classify and rank all tests across ordered runs."""
    triaged: list[tuple[TestHistory, str, float]] = []
    skipped_only: list[str] = []
    for history in aggregate_runs(runs):
        label = classify(history)
        if label is None:
            skipped_only.append(history.identifier)
            continue
        triaged.append((history, label, _flakiness(history)))

    triaged.sort(key=lambda item: (-item[2], -item[0].failed, item[0].identifier))
    tests = tuple(
        TestTriage(
            rank=index,
            identifier=history.identifier,
            classification=label,
            executed=history.executed,
            passed=history.passed,
            failed=history.failed,
            skipped=history.skipped,
            pass_rate=history.passed / history.executed,
            flakiness=flakiness,
            duration_p95_s=_p95(history.durations_s),
        )
        for index, (history, label, flakiness) in enumerate(triaged, start=1)
    )
    return FlakinessReport(
        runs=len(runs), tests=tests, skipped_only=tuple(sorted(skipped_only))
    )


def to_dict(report: FlakinessReport) -> dict[str, object]:
    """Plain-data form of the report, suitable for ``json.dumps``."""
    return {
        "runs": report.runs,
        "summary": {
            "tests": len(report.tests),
            "classifications": report.counts(),
            "skipped_only": list(report.skipped_only),
        },
        "tests": [
            {
                "rank": t.rank,
                "identifier": t.identifier,
                "classification": t.classification,
                "executed": t.executed,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": t.pass_rate,
                "flakiness": t.flakiness,
                "duration_p95_s": t.duration_p95_s,
            }
            for t in report.tests
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, fixed indentation, trailing newline."""
    return json.dumps(to_dict(report), sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table ranked by flakiness, then failure count."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.runs}",
        "",
    ]
    if not report.tests:
        lines.append("No classified tests.")
    else:
        lines += [
            "| Rank | Test | Classification | Executed | Passed | Failed | "
            "Skipped | Pass rate | Flakiness | Duration p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for t in report.tests:
            lines.append(
                f"| {t.rank} | {_cell(t.identifier)} | {t.classification} | "
                f"{t.executed} | {t.passed} | {t.failed} | {t.skipped} | "
                f"{t.pass_rate:.6f} | {t.flakiness:.6f} | {t.duration_p95_s:.6f} |"
            )
    if report.skipped_only:
        lines += ["", "Skipped in every run (not classified):", ""]
        lines += [f"- {_cell(name)}" for name in report.skipped_only]
    return "\n".join(lines) + "\n"
