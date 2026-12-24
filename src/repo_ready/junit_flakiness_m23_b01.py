"""Classify test flakiness across ordered CI runs of JUnit XML reports.

``analyze_runs`` takes the JUnit XML text of several CI runs, oldest first,
and classifies every test identifier as one of:

- ``stable_pass``: never failed in any run (skipped runs are ignored);
- ``stable_fail``: failed in every run where it executed;
- ``newly_regressed``: passed in the earliest executed runs, then switched
  to failing once and kept failing;
- ``flaky``: any other mix of passing and failing outcomes.

Each result carries exact pass counts, the pass rate over executed runs
(``passed / (passed + failed)``), a flakiness score (status transitions
divided by the number of transitions possible), and the 95th percentile of
the ``time`` attributes (nearest-rank method).

Parsing is delegated to :func:`repo_ready.junit_parser.parse_junit_xml`, so
DOCTYPE/ENTITY payloads are rejected fail-closed before any element is read.
Results are ranked by flakiness, then failure count, then identifier, and
:func:`to_json` and :func:`to_markdown` render them in that order.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class TestClassification:
    """The aggregated outcome history of one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executions: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    duration_p95: float | None
    flakiness: float


def _merge(current: str | None, status: str) -> str:
    """Combine two outcomes of the same test within one run (failure wins)."""
    if current == FAILED or status == FAILED:
        return FAILED
    if current == PASSED or status == PASSED:
        return PASSED
    return SKIPPED


def _duration(value: str | None) -> float | None:
    """Return a non-negative finite ``time`` attribute, or ``None``."""
    if value is None:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _parse_run(xml_text: str) -> tuple[dict[str, str], dict[str, list[float]]]:
    """Return per-test status and durations for one run, in report order."""
    summary = parse_junit_xml(xml_text)  # rejects DOCTYPE and malformed XML
    statuses: dict[str, str] = {}
    durations: dict[str, list[float]] = {}
    if not summary.cases:
        return statuses, durations

    root = ET.fromstring(xml_text.lstrip(_BOM))
    testcases = [
        element
        for element in root.iter()
        if isinstance(element.tag, str)
        and element.tag.rsplit("}", 1)[-1] == "testcase"
    ]
    # parse_junit_xml walks the same elements in the same order.
    for case, element in zip(summary.cases, testcases):
        statuses[case.identifier] = _merge(statuses.get(case.identifier), case.status)
        value = _duration(element.get("time"))
        if value is not None:
            durations.setdefault(case.identifier, []).append(value)
    return statuses, durations


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` when there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n)
    return ordered[rank - 1]


def _classify(
    identifier: str, statuses: Sequence[str], durations: Sequence[float]
) -> TestClassification:
    """Classify one test from its ordered per-run statuses."""
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    skipped = statuses.count(SKIPPED)
    executed = [status for status in statuses if status != SKIPPED]
    executions = passed + failed

    pass_rate = passed / executions if executions else None
    transitions = sum(
        1 for before, after in zip(executed, executed[1:]) if before != after
    )
    flakiness = transitions / (len(executed) - 1) if len(executed) > 1 else 0.0

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif executed[0] == PASSED and transitions == 1:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestClassification(
        identifier=identifier,
        classification=classification,
        executions=executions,
        passed=passed,
        failed=failed,
        skipped=skipped,
        pass_rate=pass_rate,
        duration_p95=_p95(durations),
        flakiness=flakiness,
    )


def _ranked(results: Iterable[TestClassification]) -> list[TestClassification]:
    """Order by flakiness, then failure count (both descending), then identifier."""
    return sorted(
        results, key=lambda item: (-item.flakiness, -item.failed, item.identifier)
    )


def analyze_runs(runs: Sequence[str]) -> tuple[TestClassification, ...]:
    """Classify every test seen across ``runs``, ranked for triage.

    ``runs`` is an ordered sequence of JUnit XML documents, oldest first.  A
    test absent from a run contributes no outcome for that run.  Within one
    run, a test with several cases fails if any case failed, otherwise passes
    if any case passed, otherwise is skipped.

    Raises:
        TypeError: if ``runs`` is a string or any run is not a ``str``.
        ValueError: if a run declares a DOCTYPE or is malformed XML.
    """
    if isinstance(runs, str):
        raise TypeError("runs must be a sequence of JUnit XML strings")

    history: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for xml_text in runs:
        statuses, run_durations = _parse_run(xml_text)
        for identifier, status in statuses.items():
            history.setdefault(identifier, []).append(status)
        for identifier, values in run_durations.items():
            durations.setdefault(identifier, []).extend(values)

    results = [
        _classify(identifier, history[identifier], durations.get(identifier, []))
        for identifier in history
    ]
    return tuple(_ranked(results))


def to_json(results: Iterable[TestClassification]) -> str:
    """Render results as deterministic JSON (sorted keys, ranked ``tests``)."""
    payload = {"tests": [asdict(item) for item in _ranked(results)]}
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def to_markdown(results: Iterable[TestClassification]) -> str:
    """Render results as a Markdown triage table, ranked like :func:`analyze_runs`."""
    lines = [
        "| Rank | Test | Classification | Executions | Passed | Failed | Skipped "
        "| Pass rate | p95 duration (s) | Flakiness |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, item in enumerate(_ranked(results), start=1):
        name = item.identifier.replace("\n", " ").replace("|", "\\|")
        pass_rate = "-" if item.pass_rate is None else f"{item.pass_rate:.4f}"
        p95 = "-" if item.duration_p95 is None else f"{item.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {name} | {item.classification} | {item.executions} "
            f"| {item.passed} | {item.failed} | {item.skipped} | {pass_rate} "
            f"| {p95} | {item.flakiness:.4f} |"
        )
    return "\n".join(lines) + "\n"
