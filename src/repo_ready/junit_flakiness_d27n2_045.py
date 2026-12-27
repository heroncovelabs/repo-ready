"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  :func:`parse_junit_run` turns one report
into per-test results using :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE>`` declaration are rejected by the parser itself: the
``XMLParser`` target is a ``TreeBuilder`` whose ``doctype()`` callback raises,
so no entity can be declared or expanded.  This covers UTF-16 input with or
without a byte order mark, because the parser detects the declaration after
decoding, not the raw bytes.

:func:`analyze` takes the ordered runs (oldest first) and classifies every
executed test as one of:

``stable_pass``
    passed in every run where it executed.
``stable_fail``
    failed in every run where it executed.
``newly_regressed``
    passed in the earliest executed run, then failed from some run onward,
    with no recovery afterwards (exactly one pass-to-fail transition).
``flaky``
    any other mix of outcomes, including fail-then-pass recoveries and
    alternating results.

Skipped outcomes are not executions: they do not count toward pass rates and
are ignored when looking at transitions.  A test that was only ever skipped is
listed in :attr:`TriageReport.unexecuted` and not classified.  A test missing
from a run is likewise not counted for that run.

Within a single run, several ``<testcase>`` elements with the same identifier
are merged: the test fails if any of them failed, is skipped if all of them
were skipped, and otherwise passes.  Their durations are summed.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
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
_P95_NUMERATOR = 95
_P95_DENOMINATOR = 100


class DoctypeRejectedError(ValueError):
    """Raised when a JUnit document declares a DOCTYPE (and so entities)."""


class _NoDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that refuses the DOCTYPE callback issued by expat."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise DoctypeRejectedError(
            "JUnit XML with a DOCTYPE or ENTITY declaration is not supported"
        )


@dataclass(frozen=True)
class TestResult:
    """Outcome and duration (seconds) of one test in one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: Decimal = Decimal(0)


@dataclass(frozen=True)
class TestTriage:
    """Aggregated multi-run statistics and classification for one test."""

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    pass_rate: Fraction
    duration_p95: Decimal
    transitions: int

    @property
    def flakiness(self) -> Fraction:
        """Share of consecutive executed run pairs whose outcome changed."""
        if self.executed_runs < 2:
            return Fraction(0)
        return Fraction(self.transitions, self.executed_runs - 1)


@dataclass(frozen=True)
class TriageReport:
    """Classified tests ranked by flakiness and failure count."""

    run_count: int
    tests: tuple[TestTriage, ...]
    unexecuted: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping; ``tests`` is in ranked order."""
        return {
            "run_count": self.run_count,
            "tests": [
                {
                    "identifier": test.identifier,
                    "classification": test.classification,
                    "executed_runs": test.executed_runs,
                    "passed_runs": test.passed_runs,
                    "failed_runs": test.failed_runs,
                    "pass_rate": str(test.pass_rate),
                    "duration_p95": format(test.duration_p95, "f"),
                    "transitions": test.transitions,
                    "flakiness": str(test.flakiness),
                }
                for test in self.tests
            ],
            "unexecuted": sorted(self.unexecuted),
        }

    def to_json(self) -> str:
        """Deterministic JSON: sorted keys, ranked test order."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """Markdown triage table, ranked like :attr:`tests`."""
        lines = [
            f"# Flaky test triage ({self.run_count} runs)",
            "",
            "| Rank | Test | Classification | Runs | Pass rate | Failed runs "
            "| Flakiness | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, test in enumerate(self.tests, start=1):
            lines.append(
                f"| {rank} | {_escape_cell(test.identifier)} | "
                f"{test.classification} | {test.executed_runs} | "
                f"{test.pass_rate} | {test.failed_runs} | "
                f"{test.flakiness} | {format(test.duration_p95, 'f')} |"
            )
        if self.unexecuted:
            names = ", ".join(_escape_cell(name) for name in self.unexecuted)
            lines += ["", f"Skipped in every run (not classified): {names}"]
        return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> Decimal:
    if raw is None or not raw.strip():
        return Decimal(0)
    try:
        value = Decimal(raw.strip())
    except InvalidOperation:
        raise ValueError("invalid testcase time attribute") from None
    if not value.is_finite() or value < 0:
        raise ValueError("testcase time attribute must be a finite, non-negative number")
    return value


def _case_status(testcase: ET.Element) -> str:
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def _parse_root(data: str | bytes) -> ET.Element:
    parser = ET.XMLParser(target=_NoDoctypeBuilder())
    try:
        parser.feed(data)
        root = parser.close()
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return root


def parse_junit_run(data: str | bytes) -> tuple[TestResult, ...]:
    """Parse one JUnit XML report into per-identifier results.

    Every ``<testcase>`` at any depth is read, namespaces ignored.  Empty or
    whitespace-only documents yield no results.  Results are returned sorted
    by identifier, with duplicates within the run merged as described in the
    module docstring.

    Raises:
        TypeError: if ``data`` is neither ``str`` nor ``bytes``.
        DoctypeRejectedError: (a ``ValueError``) if the document declares a
            DOCTYPE or ENTITY, whatever its encoding.
        ValueError: if the XML is malformed or a time attribute is invalid.
            Messages never include document content.
    """
    if not isinstance(data, (str, bytes)):
        raise TypeError("JUnit XML must be str or bytes")
    if not data.strip():
        return ()
    root = _parse_root(data)

    merged: dict[str, tuple[set[str], Decimal]] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(p for p in (classname, name) if p) or "<unnamed>"
        statuses, total = merged.get(identifier, (set(), Decimal(0)))
        statuses.add(_case_status(element))
        merged[identifier] = (statuses, total + _parse_duration(element.get("time")))

    results = []
    for identifier in sorted(merged):
        statuses, total = merged[identifier]
        if FAILED in statuses:
            status = FAILED
        elif statuses == {SKIPPED}:
            status = SKIPPED
        else:
            status = PASSED
        results.append(TestResult(identifier, status, total))
    return tuple(results)


def _p95(durations: Sequence[Decimal]) -> Decimal:
    """Nearest-rank 95th percentile, computed exactly."""
    if not durations:
        return Decimal(0)
    ordered = sorted(durations)
    count = len(ordered)
    rank = -(-_P95_NUMERATOR * count // _P95_DENOMINATOR)  # ceil(0.95 * n)
    return ordered[max(rank, 1) - 1]


def _classify(statuses: Sequence[str]) -> tuple[str, int]:
    """Return (classification, transitions) for executed statuses in order."""
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    if transitions == 0:
        return (STABLE_PASS if statuses[0] == PASSED else STABLE_FAIL), 0
    if transitions == 1 and statuses[0] == PASSED:
        return NEWLY_REGRESSED, 1
    return FLAKY, transitions


def analyze(runs: Iterable[Iterable[TestResult]]) -> TriageReport:
    """Aggregate ordered CI runs (oldest first) into a :class:`TriageReport`.

    ``runs`` holds one iterable of :class:`TestResult` per run, as returned by
    :func:`parse_junit_run`.  An empty list of runs, or runs without results,
    yield an empty report.
    """
    history: dict[str, list[TestResult]] = {}
    run_count = 0
    for run in runs:
        run_count += 1
        seen: set[str] = set()
        for result in run:
            if result.identifier in seen:
                raise ValueError(
                    "duplicate identifier within one run; pass parse_junit_run output"
                )
            seen.add(result.identifier)
            history.setdefault(result.identifier, []).append(result)

    classified: list[TestTriage] = []
    unexecuted: list[str] = []
    for identifier in sorted(history):
        executions = [r for r in history[identifier] if r.status != SKIPPED]
        if not executions:
            unexecuted.append(identifier)
            continue
        statuses = [r.status for r in executions]
        classification, transitions = _classify(statuses)
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        classified.append(
            TestTriage(
                identifier=identifier,
                classification=classification,
                executed_runs=len(statuses),
                passed_runs=passed,
                failed_runs=failed,
                pass_rate=Fraction(passed, len(statuses)),
                duration_p95=_p95([r.duration for r in executions]),
                transitions=transitions,
            )
        )

    ranked = sorted(
        classified,
        key=lambda t: (-t.flakiness, -t.failed_runs, t.identifier),
    )
    return TriageReport(
        run_count=run_count,
        tests=tuple(ranked),
        unexecuted=tuple(unexecuted),
    )


def analyze_junit_documents(documents: Iterable[str | bytes]) -> TriageReport:
    """Parse each JUnit XML document in run order, then :func:`analyze` them."""
    return analyze(parse_junit_run(document) for document in documents)


__all__ = [
    "DoctypeRejectedError",
    "FAILED",
    "FLAKY",
    "NEWLY_REGRESSED",
    "PASSED",
    "SKIPPED",
    "STABLE_FAIL",
    "STABLE_PASS",
    "TestResult",
    "TestTriage",
    "TriageReport",
    "analyze",
    "analyze_junit_documents",
    "parse_junit_run",
]
