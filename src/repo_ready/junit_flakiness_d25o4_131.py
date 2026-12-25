"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  Runs are supplied in chronological order
and parsed with :func:`repo_ready.junit_parser.parse_junit_xml`, which rejects
DOCTYPE/ENTITY payloads before parsing.  Outcomes are aggregated per test
identifier and classified as:

* ``stable_pass``  - every run that executed the test passed.
* ``stable_fail``  - every run that executed the test failed.
* ``flaky``        - the test both passed and failed across the executed runs.
* ``newly_regressed`` - the test passed in every earlier executed run, failed
  in the latest executed run, and is not stable_fail (it has flipped to
  failing at the end of the history).

Tests whose only executed outcomes are skipped are reported as
``stable_skip``.  Skipped runs are not counted towards the pass rate; a test
skipped in every run has ``pass_rate`` ``None``.

Duration p95 uses the nearest-rank method over the per-run durations of the
test (seconds, from the ``time`` attribute), so the result is an exact value
taken from the input and never interpolated.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
STABLE_SKIP = "stable_skip"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, STABLE_SKIP, FLAKY, NEWLY_REGRESSED)


@dataclass(frozen=True)
class RunObservation:
    """One executed test case within one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestHistory:
    """Aggregated multi-run history of one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    duration_p95: float | None
    statuses: tuple[str, ...]

    @property
    def failure_count(self) -> int:
        """Number of runs in which the test failed."""
        return self.failed


def _nearest_rank_p95(values: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile of ``values``, or ``None``."""
    if not values:
        return None
    ordered = sorted(values)
    # Nearest-rank: rank = ceil(0.95 * n), 1-based.  Integer arithmetic keeps
    # the rank exact for every n (no floating-point drift at boundaries).
    rank = -(-95 * len(ordered) // 100)
    return ordered[rank - 1]


def _run_durations(xml_text: str) -> dict[str, list[float]]:
    """Return per-identifier durations (seconds) from one JUnit report."""
    durations: dict[str, list[float]] = {}
    root = ET.fromstring(xml_text.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}"))
    for element in root.iter():
        tag = element.tag if isinstance(element.tag, str) else ""
        if tag.rsplit("}", 1)[-1] != "testcase":
            continue
        raw = element.get("time")
        if raw is None:
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
        try:
            seconds = float(raw)
        except ValueError:
            continue
        if math.isfinite(seconds) and seconds >= 0:
            durations.setdefault(identifier, []).append(seconds)
    return durations


def parse_run_observations(xml_text: str) -> tuple[RunObservation, ...]:
    """Parse one JUnit XML run into per-test observations in report order.

    Each test case yields one :class:`RunObservation`.  The duration is the
    ``time`` attribute of the case (``None`` when absent or malformed).
    Duplicate identifiers within a run keep their report order.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the XML is malformed or declares a DOCTYPE.
    """
    summary = parse_junit_xml(xml_text)
    durations = _run_durations(xml_text) if summary.cases else {}
    seen: dict[str, int] = {}
    observations: list[RunObservation] = []
    for case in summary.cases:
        index = seen.get(case.identifier, 0)
        seen[case.identifier] = index + 1
        times = durations.get(case.identifier, [])
        duration = times[index] if index < len(times) else None
        observations.append(
            RunObservation(case.identifier, case.status, duration)
        )
    return tuple(observations)


def _classify(statuses: Sequence[str]) -> str:
    """Classify an ordered, non-empty list of executed (non-skipped) statuses."""
    if all(status == SKIPPED for status in statuses):
        return STABLE_SKIP
    executed = [status for status in statuses if status != SKIPPED]
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    if executed[-1] == FAILED and all(s == PASSED for s in executed[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def classify_history(
    runs: Sequence[str],
) -> dict[str, TestHistory]:
    """Aggregate ordered JUnit XML runs and classify every test identifier.

    ``runs`` must be ordered oldest first.  A test is looked up across all
    runs; runs in which it does not appear are ignored.  Statuses are
    compared on the executed (non-skipped) outcomes only.

    Returns a dict keyed by identifier, in sorted identifier order.

    Raises:
        TypeError: if ``runs`` is not a sequence of strings.
        ValueError: if ``runs`` is empty or any run is malformed.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML strings")
    if not runs:
        raise ValueError("at least one run is required")
    for run in runs:
        if not isinstance(run, str):
            raise TypeError("every run must be a JUnit XML str")

    history: dict[str, list[RunObservation]] = {}
    for run in runs:
        for observation in parse_run_observations(run):
            history.setdefault(observation.identifier, []).append(observation)

    result: dict[str, TestHistory] = {}
    for identifier in sorted(history):
        observations = history[identifier]
        statuses = tuple(obs.status for obs in observations)
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        skipped = statuses.count(SKIPPED)
        executed = passed + failed
        pass_rate = round(passed / executed, 6) if executed else None
        durations = [
            obs.duration for obs in observations if obs.duration is not None
        ]
        result[identifier] = TestHistory(
            identifier=identifier,
            classification=_classify(statuses),
            runs=len(observations),
            passed=passed,
            failed=failed,
            skipped=skipped,
            pass_rate=pass_rate,
            duration_p95=_nearest_rank_p95(durations),
            statuses=statuses,
        )
    return result


def _ranked(histories: Mapping[str, TestHistory]) -> list[TestHistory]:
    """Return non-stable-pass histories ranked by flakiness then failures.

    Ranking: flaky first, then by failure count (descending), then by
    identifier, so the order is fully deterministic.
    """
    def key(item: TestHistory) -> tuple[int, int, int, str]:
        return (
            0 if item.classification == FLAKY else 1,
            -item.failure_count,
            0 if item.classification == NEWLY_REGRESSED else 1,
            item.identifier,
        )

    return sorted(histories.values(), key=key)


def to_json(histories: Mapping[str, TestHistory]) -> str:
    """Serialise the classification as deterministic, sorted JSON.

    The top-level object has ``"tests"`` (a list sorted by identifier) and
    ``"summary"`` (count per classification).  Output uses sorted keys and
    a fixed indent so repeated runs produce identical bytes.
    """
    tests = [
        {
            "identifier": item.identifier,
            "classification": item.classification,
            "runs": item.runs,
            "passed": item.passed,
            "failed": item.failed,
            "skipped": item.skipped,
            "pass_rate": item.pass_rate,
            "duration_p95": item.duration_p95,
            "statuses": list(item.statuses),
        }
        for item in sorted(histories.values(), key=lambda h: h.identifier)
    ]
    summary = {name: 0 for name in CLASSIFICATIONS}
    for item in histories.values():
        summary[item.classification] += 1
    return json.dumps(
        {"tests": tests, "summary": summary}, sort_keys=True, indent=2
    ) + "\n"


def to_markdown(histories: Mapping[str, TestHistory]) -> str:
    """Render a Markdown triage table of non-stable-pass tests.

    Rows are ranked by flakiness (flaky first), then failure count (most
    first), then identifier.  Pipes in identifiers are escaped.  An empty
    table body is rendered when no test needs triage.
    """
    lines = [
        "| Rank | Test | Classification | Runs | Failed | Pass rate | Duration p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    rows = [item for item in _ranked(histories) if item.classification != STABLE_PASS]
    for rank, item in enumerate(rows, start=1):
        pass_rate = "n/a" if item.pass_rate is None else f"{item.pass_rate:.6f}"
        p95 = "n/a" if item.duration_p95 is None else f"{item.duration_p95:.3f}"
        name = item.identifier.replace("|", "\\|")
        lines.append(
            f"| {rank} | {name} | {item.classification} | {item.runs} "
            f"| {item.failed} | {pass_rate} | {p95} |"
        )
    return "\n".join(lines) + "\n"
