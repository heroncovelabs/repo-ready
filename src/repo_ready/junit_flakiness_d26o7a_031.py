"""Aggregate JUnit XML results across ordered CI runs and classify flaky tests.

Each run is a JUnit XML document, parsed with :func:`parse_junit_xml` (so
DOCTYPE/ENTITY payloads are rejected fail-closed).  Runs are given in
chronological order.  For every test identifier the executed outcomes
(passed or failed; skipped runs are ignored for classification) are
examined in order and the test is classified as:

* ``stable_pass``: executed at least once and never failed;
* ``stable_fail``: executed at least once and never passed;
* ``newly_regressed``: passed in an initial block of executed runs, then
  failed in every later executed run (so the most recent run failed);
* ``flaky``: any other mix of passing and failing executed outcomes.

Tests that were only ever skipped are listed in ``unexecuted``.  Pass rate
is ``passed / executed``.  ``flips`` counts adjacent executed outcomes that
differ.  ``duration_p95`` is the nearest-rank 95th percentile of the
``time`` attributes of all of the test's ``<testcase>`` elements.

Tests within a run are merged by identifier with priority failed > passed >
skipped.  Tests are ranked by flips, then failure count, then identifier.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

from repo_ready.junit_parser import (
    FAILED,
    PASSED,
    SKIPPED,
    _junit_outcome,
    _local_name,
    parse_junit_xml,
)

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_PRIORITY = {FAILED: 2, PASSED: 1, SKIPPED: 0}


@dataclass(frozen=True)
class TestHistory:
    """Cross-run history and classification of one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs_executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flips: int
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Result of analysing an ordered sequence of JUnit runs.

    ``tests`` is ranked by flips (descending), failed count (descending) and
    identifier (ascending).  ``unexecuted`` holds sorted identifiers that were
    only ever skipped.
    """

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestHistory, ...]
    unexecuted: tuple[str, ...]


def _merge(previous: str | None, status: str) -> str:
    """Combine two outcomes for the same identifier within one run."""
    if previous is None or _PRIORITY[status] > _PRIORITY[previous]:
        return status
    return previous


def _parse_time(raw: str) -> float:
    """Parse a JUnit ``time`` attribute into a finite, non-negative float."""
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be finite and non-negative")
    return value


def _read_run(xml_text: str) -> tuple[dict[str, str], dict[str, list[float]]]:
    """Return ``(statuses, durations)`` for one JUnit run, keyed by identifier."""
    statuses: dict[str, str] = {}
    for case in parse_junit_xml(xml_text).cases:
        statuses[case.identifier] = _merge(statuses.get(case.identifier), case.status)

    durations: dict[str, list[float]] = {}
    text = xml_text.lstrip(_BOM)
    if text.strip():  # already validated by parse_junit_xml above
        for element in ET.fromstring(text).iter():
            if _local_name(element.tag) != "testcase":
                continue
            raw = element.get("time")
            if raw is None:
                continue
            identifier = _junit_outcome(element).identifier
            durations.setdefault(identifier, []).append(_parse_time(raw))
    return statuses, durations


def _p95(values: list[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` when there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in integer arithmetic
    return ordered[rank - 1]


def _classify(executed: list[str]) -> str:
    """Classify a non-empty ordered list of PASSED/FAILED outcomes."""
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    # Newly regressed: a run of passes followed by a run of failures, ending
    # in a failure, i.e. the test started failing and kept failing.
    passes = 0
    while passes < len(executed) and executed[passes] == PASSED:
        passes += 1
    if passes > 0 and all(status == FAILED for status in executed[passes:]):
        return NEWLY_REGRESSED
    return FLAKY


def _validate_runs(runs: object) -> list[str]:
    """Check the run sequence and return it as a list of strings."""
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML strings")
    if not runs:
        raise ValueError("at least one JUnit run is required")
    for run in runs:
        if not isinstance(run, str):
            raise TypeError("each run must be a JUnit XML str")
    return list(runs)


def analyze_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate ordered JUnit XML runs and classify every test identifier.

    Args:
        runs: JUnit XML documents, oldest first.

    Raises:
        TypeError: if ``runs`` is not a sequence of strings.
        ValueError: if ``runs`` is empty, or a run is malformed or contains a
            DOCTYPE, or a ``time`` attribute is not a finite non-negative number.
    """
    documents = _validate_runs(runs)
    outcomes: dict[str, list[str]] = {}
    skipped: dict[str, int] = {}
    durations: dict[str, list[float]] = {}
    for document in documents:
        statuses, run_durations = _read_run(document)
        for identifier, status in statuses.items():
            if status == SKIPPED:
                skipped[identifier] = skipped.get(identifier, 0) + 1
            else:
                outcomes.setdefault(identifier, []).append(status)
            outcomes.setdefault(identifier, [])
        for identifier, values in run_durations.items():
            durations.setdefault(identifier, []).extend(values)

    tests: list[TestHistory] = []
    unexecuted: list[str] = []
    for identifier in sorted(outcomes):
        executed = outcomes[identifier]
        if not executed:
            unexecuted.append(identifier)
            continue
        passed = executed.count(PASSED)
        failed = executed.count(FAILED)
        flips = sum(1 for prev, cur in zip(executed, executed[1:]) if prev != cur)
        tests.append(
            TestHistory(
                identifier=identifier,
                classification=_classify(executed),
                runs_executed=len(executed),
                passed=passed,
                failed=failed,
                skipped=skipped.get(identifier, 0),
                pass_rate=passed / len(executed),
                flips=flips,
                duration_p95=_p95(durations.get(identifier, [])),
            )
        )

    tests.sort(key=lambda t: (-t.flips, -t.failed, t.identifier))
    return FlakinessReport(
        run_count=len(documents),
        tests=tuple(tests),
        unexecuted=tuple(unexecuted),
    )


def _history_dict(test: TestHistory) -> dict[str, object]:
    return {
        "identifier": test.identifier,
        "classification": test.classification,
        "runs_executed": test.runs_executed,
        "passed": test.passed,
        "failed": test.failed,
        "skipped": test.skipped,
        "pass_rate": round(test.pass_rate, 6),
        "flips": test.flips,
        "duration_p95": None if test.duration_p95 is None else round(test.duration_p95, 6),
    }


def report_to_json(report: FlakinessReport) -> str:
    """Render a report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "tests": [_history_dict(test) for test in report.tests],
        "unexecuted": list(report.unexecuted),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a report as a Markdown triage table, in the report's ranking order."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Flips | Failed | Duration p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {test.pass_rate:.2%} | {test.flips} | {test.failed} | {p95} |"
        )
    if report.unexecuted:
        lines += ["", "Skipped in every run: " + ", ".join(
            _md_cell(name) for name in report.unexecuted
        )]
    return "\n".join(lines) + "\n"
