"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

``aggregate_runs`` takes JUnit XML reports from ordered CI runs (oldest first)
and classifies every test seen in at least one executed run as:

- ``stable_pass``: executed in every run where it ran, and never failed;
- ``stable_fail``: failed in every executed run;
- ``newly_regressed``: passed in every earlier executed run and failed in the
  latest run in which it executed;
- ``flaky``: a mix of passes and failures that is not a clean regression.

Tests that were only ever skipped have no executed outcome and are left out
of the classification.  Each test reports its exact pass rate (passed over
executed runs), its failure count and the nearest-rank 95th percentile of the
``time`` attribute of its executed cases.

XML parsing is delegated to :func:`repo_ready.junit_parser.parse_junit_xml`, so
DOCTYPE/ENTITY payloads are rejected fail-closed.  Durations are read with
:mod:`xml.etree.ElementTree` from the same documents.

:func:`render_json` and :func:`render_markdown` produce deterministic output:
tests are ranked by flakiness (most flaky first), then by failure count
(descending), then by identifier.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from repo_ready.junit_parser import FAILED, PASSED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class RunObservation:
    """One executed test case within one CI run."""

    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcomes of one test across ordered runs.

    ``runs`` is the number of runs in which the test executed (not skipped).
    ``pass_rate`` is ``passed / runs`` rounded to 4 decimals.
    ``duration_p95`` is the nearest-rank 95th percentile of the executed
    durations in seconds.  ``latest_status`` is the status in the last run in
    which the test executed.
    """

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    pass_rate: float
    failure_count: int
    duration_p95: float
    latest_status: str

    __test__ = False  # not a pytest test class


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_identifier(testcase: ET.Element) -> str:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    return ".".join(part for part in (classname, name) if part) or "<unnamed>"


def _case_duration(testcase: ET.Element) -> float:
    raw = testcase.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid testcase time attribute: {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"testcase time must be a finite non-negative number: {raw!r}")
    return value


def _durations_by_identifier(xml_text: str) -> dict[str, list[float]]:
    """Return the durations of every case, in report order, keyed by identifier.

    The identifiers must line up with :func:`parse_junit_xml`; both use the
    same ``classname.name`` rule and report order.
    """
    durations: dict[str, list[float]] = {}
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return durations
    root = ET.fromstring(text)
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        durations.setdefault(_case_identifier(element), []).append(
            _case_duration(element)
        )
    return durations


def _nearest_rank_p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[max(rank, 1) - 1]


def _observations(xml_texts: Sequence[str]) -> dict[str, list[RunObservation]]:
    """Collect executed (non-skipped) observations per test, oldest run first."""
    observed: dict[str, list[RunObservation]] = {}
    for xml_text in xml_texts:
        summary = parse_junit_xml(xml_text)
        durations = _durations_by_identifier(xml_text)
        # Cases with the same identifier are consumed in report order.
        cursor: dict[str, int] = {}
        for case in summary.cases:
            index = cursor.get(case.identifier, 0)
            cursor[case.identifier] = index + 1
            duration = durations[case.identifier][index]
            if case.status == PASSED or case.status == FAILED:
                observed.setdefault(case.identifier, []).append(
                    RunObservation(case.status, duration)
                )
            else:
                observed.setdefault(case.identifier, [])
    return observed


def _classify(statuses: Sequence[str]) -> str:
    """Classify an ordered, non-empty sequence of executed statuses."""
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    if failed == 0:
        return STABLE_PASS
    if passed == 0:
        return STABLE_FAIL
    if statuses[-1] == FAILED and all(status == PASSED for status in statuses[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(xml_texts: Iterable[str]) -> tuple[TestHistory, ...]:
    """Classify every executed test across ordered JUnit XML runs.

    ``xml_texts`` lists the reports of each CI run, oldest first.  Tests that
    were skipped in every run they appeared in are omitted.  The result is
    sorted by identifier.

    Raises:
        TypeError: if ``xml_texts`` is not an iterable of ``str``.
        ValueError: if a report is malformed, contains a DOCTYPE or has an
            invalid ``time`` attribute.
    """
    if isinstance(xml_texts, (str, bytes)):
        raise TypeError("xml_texts must be an iterable of str, not a single string")
    texts = list(xml_texts)
    for text in texts:
        if not isinstance(text, str):
            raise TypeError("every run report must be a str")

    observed = _observations(texts)
    histories: list[TestHistory] = []
    for identifier in sorted(observed):
        runs = observed[identifier]
        if not runs:
            continue
        statuses = [run.status for run in runs]
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        histories.append(
            TestHistory(
                identifier=identifier,
                classification=_classify(statuses),
                runs=len(runs),
                passed=passed,
                failed=failed,
                pass_rate=round(passed / len(runs), 4),
                failure_count=failed,
                duration_p95=round(_nearest_rank_p95([run.duration for run in runs]), 6),
                latest_status=statuses[-1],
            )
        )
    return tuple(histories)


def _ranked(histories: Iterable[TestHistory]) -> list[TestHistory]:
    """Sort by flakiness (most flaky first), failure count, then identifier."""
    flaky_rank = {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 2, STABLE_PASS: 3}
    return sorted(
        histories,
        key=lambda h: (
            flaky_rank[h.classification],
            -h.failure_count,
            h.identifier,
        ),
    )


def render_json(histories: Iterable[TestHistory]) -> str:
    """Render the classifications as deterministic, key-sorted JSON."""
    payload = [
        {
            "identifier": h.identifier,
            "classification": h.classification,
            "runs": h.runs,
            "passed": h.passed,
            "failed": h.failed,
            "pass_rate": h.pass_rate,
            "failure_count": h.failure_count,
            "duration_p95": h.duration_p95,
            "latest_status": h.latest_status,
        }
        for h in _ranked(histories)
    ]
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(histories: Iterable[TestHistory]) -> str:
    """Render a Markdown triage table ranked by flakiness and failures."""
    lines = [
        "| Rank | Test | Classification | Runs | Pass rate | Failures | p95 (s) | Latest |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, h in enumerate(_ranked(histories), start=1):
        identifier = h.identifier.replace("|", "\\|")
        lines.append(
            f"| {rank} | {identifier} | {h.classification} | {h.runs} "
            f"| {h.pass_rate:.4f} | {h.failure_count} | {h.duration_p95:.6f} "
            f"| {h.latest_status} |"
        )
    return "\n".join(lines) + "\n"
