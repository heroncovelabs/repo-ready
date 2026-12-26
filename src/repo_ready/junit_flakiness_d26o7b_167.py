"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is one JUnit XML document.  Runs are supplied in chronological
order (oldest first); :func:`analyze_runs` folds them into one
:class:`FlakinessReport` in which every test is classified as one of:

``stable_pass``
    executed in at least one run and passed in every executed run.
``stable_fail``
    executed in at least one run and failed in every executed run.
``newly_regressed``
    passed in one or more executed runs, then failed in every executed run
    since (a regression that did not recover).
``flaky``
    any other mix of passing and failing executed runs (including a test
    that failed and later recovered).

Skipped outcomes never count as executions: they are excluded from pass
rates, flip counts and duration statistics.  A test that was only ever
skipped is listed under ``not_executed`` instead of being classified.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` marker is rejected before parsing (fail-closed),
so no entity is defined or expanded.  Error messages never echo document
content.

Output is deterministic: :func:`to_json` emits sorted keys and
:func:`to_markdown` emits rows in the same ranking order, which is by
flakiness score (descending), then failure count (descending), then test
identifier (ascending).
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_REJECTED_MARKERS = ("<!DOCTYPE", "<!ENTITY")
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


class JUnitRejectedError(ValueError):
    """Raised for JUnit XML that is malformed or uses DOCTYPE/ENTITY markup."""


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` from one run."""

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcomes for one test across ordered runs.

    ``outcomes`` holds the executed statuses (``passed``/``failed``) in run
    order, skipped runs excluded.  ``durations`` holds the run durations of
    executed runs that reported a ``time`` attribute.
    """

    identifier: str
    outcomes: tuple[str, ...]
    durations: tuple[float, ...]
    skipped: int
    classification: str
    pass_rate: float | None
    flips: int
    flakiness: float
    duration_p95: float | None

    @property
    def executed(self) -> int:
        return len(self.outcomes)

    @property
    def passed(self) -> int:
        return self.outcomes.count(PASSED)

    @property
    def failed(self) -> int:
        return self.outcomes.count(FAILED)


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`.

    ``tests`` is ranked (flakiness desc, failures desc, identifier asc).
    ``not_executed`` lists identifiers that only ever reported skipped.
    """

    run_count: int
    tests: tuple[TestHistory, ...]
    not_executed: tuple[str, ...] = field(default_factory=tuple)

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, including zero entries."""
        result = {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0}
        for test in self.tests:
            result[test.classification] += 1
        return result


# ---------------------------------------------------------------- parsing


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_time(raw: str | None) -> float | None:
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _case_from_element(element: ET.Element) -> CaseResult:
    name = (element.get("name") or "").strip()
    classname = (element.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in element}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(
        identifier=identifier,
        status=status,
        duration=_parse_time(element.get("time")),
    )


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into per-case results in report order.

    Every ``<testcase>`` at any nesting depth is counted; namespaces are
    ignored.  Blank input yields no cases.  If a test id appears more than
    once in the same run, the run's status is ``failed`` if any instance
    failed, otherwise ``passed`` if any instance passed, otherwise ``skipped``.

    Raises:
        TypeError: if ``xml_text`` is not a ``str``.
        JUnitRejectedError: if the document contains a DOCTYPE or ENTITY
            declaration, or is not well-formed XML.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    upper = text.upper()
    for marker in _REJECTED_MARKERS:
        if marker in upper:
            raise JUnitRejectedError(
                "JUnit XML with DOCTYPE/ENTITY declarations is rejected"
            )
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise JUnitRejectedError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    cases = [
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    ]
    return _merge_duplicates(cases)


def _merge_duplicates(cases: Sequence[CaseResult]) -> tuple[CaseResult, ...]:
    grouped: dict[str, list[CaseResult]] = {}
    order: list[str] = []
    for case in cases:
        if case.identifier not in grouped:
            grouped[case.identifier] = []
            order.append(case.identifier)
        grouped[case.identifier].append(case)

    merged: list[CaseResult] = []
    for identifier in order:
        group = grouped[identifier]
        statuses = {case.status for case in group}
        if FAILED in statuses:
            status = FAILED
        elif PASSED in statuses:
            status = PASSED
        else:
            status = SKIPPED
        durations = [c.duration for c in group if c.duration is not None]
        duration = sum(durations) if durations else None
        merged.append(CaseResult(identifier, status, duration))
    return tuple(merged)


# ------------------------------------------------------------- statistics


def percentile_nearest_rank(values: Iterable[float], percent: float) -> float | None:
    """Nearest-rank percentile: the value at ceil(percent/100 * n) (1-based)."""
    ordered = sorted(values)
    if not ordered:
        return None
    rank = math.ceil(percent / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def _classify(outcomes: Sequence[str]) -> str:
    if all(o == PASSED for o in outcomes):
        return STABLE_PASS
    if all(o == FAILED for o in outcomes):
        return STABLE_FAIL
    # Passes followed by an unbroken streak of failures: a regression that
    # did not recover.  Any other mix is flaky.
    first_fail = outcomes.index(FAILED)
    if first_fail > 0 and all(o == FAILED for o in outcomes[first_fail:]):
        return NEWLY_REGRESSED
    return FLAKY


def _history(
    identifier: str,
    per_run: Sequence[CaseResult | None],
) -> TestHistory:
    """Build a history from one entry per run (``None`` = not present)."""
    outcomes: list[str] = []
    durations: list[float] = []
    skipped = 0
    for case in per_run:
        if case is None:
            continue
        if case.status == SKIPPED:
            skipped += 1
            continue
        outcomes.append(case.status)
        if case.duration is not None:
            durations.append(case.duration)

    executed = len(outcomes)
    flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
    return TestHistory(
        identifier=identifier,
        outcomes=tuple(outcomes),
        durations=tuple(durations),
        skipped=skipped,
        classification=_classify(outcomes) if outcomes else "",
        pass_rate=(outcomes.count(PASSED) / executed) if executed else None,
        flips=flips,
        flakiness=(flips / (executed - 1)) if executed > 1 else 0.0,
        duration_p95=percentile_nearest_rank(durations, 95),
    )


def analyze_runs(runs_xml: Sequence[str]) -> FlakinessReport:
    """Aggregate ordered JUnit XML runs (oldest first) into a report.

    An empty sequence, or runs with empty suites, produce a report with no
    classified tests.  Any rejected document aborts the whole analysis with
    :class:`JUnitRejectedError`.
    """
    parsed = [parse_junit_run(text) for text in runs_xml]
    run_maps: list[dict[str, CaseResult]] = [
        {case.identifier: case for case in run} for run in parsed
    ]
    identifiers = sorted({case.identifier for run in parsed for case in run})

    histories: list[TestHistory] = []
    not_executed: list[str] = []
    for identifier in identifiers:
        history = _history(
            identifier, [run_map.get(identifier) for run_map in run_maps]
        )
        if history.executed:
            histories.append(history)
        else:
            not_executed.append(identifier)

    histories.sort(key=lambda h: (-h.flakiness, -h.failed, h.identifier))
    return FlakinessReport(
        run_count=len(parsed),
        tests=tuple(histories),
        not_executed=tuple(not_executed),
    )


# ---------------------------------------------------------------- output


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def to_dict(report: FlakinessReport) -> dict[str, object]:
    """Plain-data form of ``report`` with stable, sorted content."""
    return {
        "run_count": report.run_count,
        "counts": report.counts(),
        "not_executed": sorted(report.not_executed),
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "executed": t.executed,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": _round(t.pass_rate),
                "flips": t.flips,
                "flakiness": _round(t.flakiness),
                "duration_p95": _round(t.duration_p95),
            }
            for t in report.tests
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON (sorted keys, fixed indentation, trailing newline)."""
    return json.dumps(to_dict(report), sort_keys=True, indent=2) + "\n"


def _fmt(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table, ranked like :attr:`FlakinessReport.tests`."""
    lines = [
        "| Rank | Test | Classification | Runs | Passed | Failed | Skipped "
        "| Pass rate | Flips | Flakiness | p95 duration (s) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, t in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{t.identifier}` | {t.classification} | {t.executed} "
            f"| {t.passed} | {t.failed} | {t.skipped} | {_fmt(t.pass_rate)} "
            f"| {t.flips} | {_fmt(t.flakiness)} | {_fmt(t.duration_p95, 3)} |"
        )
    if report.not_executed:
        lines.append("")
        lines.append("Not executed (skipped in every run): " + ", ".join(
            f"`{name}`" for name in sorted(report.not_executed)
        ))
    return "\n".join(lines) + "\n"
