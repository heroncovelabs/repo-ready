"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  :func:`parse_junit_run` turns one report
into a per-test outcome map (via :mod:`repo_ready.junit_parser`, which rejects
DOCTYPE/ENTITY payloads before parsing).  :func:`classify_runs` aggregates an
ordered sequence of runs and classifies every test as:

* ``stable_pass``      - ran at least once and never failed; passed every time
                         it ran (skipped runs are ignored for classification).
* ``stable_fail``      - failed in every run in which it ran (and ran at least once).
* ``flaky``            - both passed and failed across the runs it ran in.
* ``newly_regressed``  - passed in every earlier run in which it ran, failed in
                         the most recent run in which it ran, and did so after
                         at least one earlier passing run.
* ``skipped``          - only ever skipped; it has no pass/fail evidence.

Pass rate is ``passed / (passed + failed)`` over the runs in which the test
was executed (skips excluded), rounded to 4 decimals; ``None`` when the test
was never executed.  Duration p95 uses the nearest-rank method on the
per-run durations of executed cases (skips excluded); ``None`` when there are
no timed executions.

Output is deterministic: tests are sorted by identifier, and the JSON and
Markdown triage tables rank rows by flakiness (descending), then failure
count (descending), then identifier (ascending).
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
SKIPPED_ONLY = "skipped"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED_ONLY)

_PASS_RATE_DIGITS = 4


@dataclass(frozen=True)
class CaseRun:
    """One execution of one test in one CI run.

    ``status`` is ``passed``, ``failed`` or ``skipped``.  ``duration`` is the
    ``time`` attribute of the testcase in seconds, or ``None`` if absent.
    """

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class RunReport:
    """Parsed outcomes of one CI run, in report order."""

    cases: tuple[CaseRun, ...]


@dataclass(frozen=True)
class TestAggregate:
    """Cross-run aggregate for one test identifier."""

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    duration_p95: float | None


def _parse_duration(raw: str | None) -> float | None:
    """Parse a JUnit ``time`` attribute; ``None`` when absent or unparsable."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _case_durations(xml_text: str) -> dict[str, float]:
    """Map identifier -> duration for every testcase element with a valid time.

    Duplicate identifiers keep the largest duration, so the value is
    independent of element order.
    """
    durations: dict[str, float] = {}
    root = ET.fromstring(xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}"))
    for element in root.iter():
        tag = element.tag if isinstance(element.tag, str) else ""
        if tag.rsplit("}", 1)[-1] != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(p for p in (classname, name) if p) or "<unnamed>"
        duration = _parse_duration(element.get("time"))
        if duration is None:
            continue
        durations[identifier] = max(duration, durations.get(identifier, duration))
    return durations


def parse_junit_run(xml_text: str) -> RunReport:
    """Parse one JUnit XML report into a :class:`RunReport`.

    Case order follows the report.  Duplicate identifiers within one run are
    kept as separate :class:`CaseRun` entries.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the report has a DOCTYPE, is malformed, or contains
            entity declarations (propagated from the JUnit parser).
    """
    summary = parse_junit_xml(xml_text)
    durations = _case_durations(xml_text) if summary.cases else {}
    return RunReport(
        cases=tuple(
            CaseRun(
                identifier=case.identifier,
                status=case.status,
                duration=durations.get(case.identifier),
            )
            for case in summary.cases
        )
    )


def _nearest_rank_p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` for an empty sequence."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a test from its ordered non-skipped statuses.

    ``statuses`` contains only ``passed``/``failed`` entries, oldest first,
    and is never empty when called for a test with executions.
    """
    if all(s == PASSED for s in statuses):
        return STABLE_PASS
    if all(s == FAILED for s in statuses):
        return STABLE_FAIL
    # Mixed history: regression if every earlier execution passed and the
    # latest one failed; otherwise the test is flaky.
    if statuses[-1] == FAILED and all(s == PASSED for s in statuses[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Iterable[RunReport]) -> tuple[TestAggregate, ...]:
    """Aggregate ordered CI runs and classify every test identifier.

    ``runs`` must be ordered oldest to newest.  Results are sorted by
    identifier.  A test seen only as skipped is classified ``skipped``.

    Raises:
        TypeError: if an element of ``runs`` is not a :class:`RunReport`.
    """
    ordered_runs = list(runs)
    for run in ordered_runs:
        if not isinstance(run, RunReport):
            raise TypeError("runs must contain RunReport instances")

    history: dict[str, list[CaseRun]] = {}
    for run in ordered_runs:
        for case in run.cases:
            history.setdefault(case.identifier, []).append(case)

    aggregates: list[TestAggregate] = []
    for identifier in sorted(history):
        cases = history[identifier]
        executed = [c for c in cases if c.status != SKIPPED]
        passed = sum(1 for c in executed if c.status == PASSED)
        failed = len(executed) - passed
        skipped = len(cases) - len(executed)

        if executed:
            classification = _classify([c.status for c in executed])
            pass_rate = round(passed / len(executed), _PASS_RATE_DIGITS)
        else:
            classification = SKIPPED_ONLY
            pass_rate = None

        durations = [c.duration for c in executed if c.duration is not None]
        aggregates.append(
            TestAggregate(
                identifier=identifier,
                classification=classification,
                runs=len(cases),
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=pass_rate,
                duration_p95=_nearest_rank_p95(durations),
            )
        )
    return tuple(aggregates)


def flakiness_score(aggregate: TestAggregate) -> float:
    """Return a flakiness score in ``[0, 1]``: 1 minus the pass rate.

    A test that never executed (or only skipped) scores ``0.0``.
    """
    if aggregate.pass_rate is None:
        return 0.0
    return round(1.0 - aggregate.pass_rate, _PASS_RATE_DIGITS)


def _ranked(aggregates: Iterable[TestAggregate]) -> list[TestAggregate]:
    """Rank by flakiness desc, failure count desc, then identifier asc."""
    return sorted(
        aggregates,
        key=lambda a: (-flakiness_score(a), -a.failed, a.identifier),
    )


def _row(aggregate: TestAggregate) -> dict[str, object]:
    """Convert one aggregate into a JSON-ready mapping with stable keys."""
    return {
        "identifier": aggregate.identifier,
        "classification": aggregate.classification,
        "runs": aggregate.runs,
        "passed": aggregate.passed,
        "failed": aggregate.failed,
        "skipped": aggregate.skipped,
        "pass_rate": aggregate.pass_rate,
        "duration_p95": aggregate.duration_p95,
        "flakiness": flakiness_score(aggregate),
    }


def render_json(aggregates: Iterable[TestAggregate]) -> str:
    """Render aggregates as deterministic JSON ranked by flakiness.

    Keys are sorted and rows are ordered by flakiness (desc), failure count
    (desc), then identifier (asc).

    Raises:
        TypeError: if an element is not a :class:`TestAggregate`.
    """
    items = list(aggregates)
    for item in items:
        if not isinstance(item, TestAggregate):
            raise TypeError("aggregates must contain TestAggregate instances")
    rows = [_row(item) for item in _ranked(items)]
    return json.dumps({"tests": rows}, sort_keys=True, indent=2) + "\n"


def _md_cell(value: object) -> str:
    """Format a value for a Markdown table cell."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value).replace("|", "\\|")


def render_markdown(aggregates: Iterable[TestAggregate]) -> str:
    """Render aggregates as a Markdown triage table ranked like :func:`render_json`.

    Raises:
        TypeError: if an element is not a :class:`TestAggregate`.
    """
    items = list(aggregates)
    for item in items:
        if not isinstance(item, TestAggregate):
            raise TypeError("aggregates must contain TestAggregate instances")
    lines = [
        "| # | Test | Classification | Runs | Failed | Pass rate | Flakiness | Duration p95 |",
        "|---|------|----------------|------|--------|-----------|-----------|--------------|",
    ]
    for rank, item in enumerate(_ranked(items), start=1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(rank),
                    _md_cell(item.identifier),
                    _md_cell(item.classification),
                    _md_cell(item.runs),
                    _md_cell(item.failed),
                    _md_cell(item.pass_rate),
                    _md_cell(flakiness_score(item)),
                    _md_cell(item.duration_p95),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
