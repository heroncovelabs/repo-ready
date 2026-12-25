"""Classify test flakiness across ordered JUnit XML CI runs.

``analyze_runs`` takes the JUnit XML text of each CI run, oldest first, and
aggregates every test's outcomes into one of four classifications:

- ``stable_pass``: executed at least once and never failed;
- ``stable_fail``: executed at least once and never passed;
- ``newly_regressed``: passed in one or more leading runs, then failed in every
  run after the first failure;
- ``flaky``: any other mix of passes and failures.

Skipped runs of a test are ignored for classification and pass rates. A test
that was skipped in every run is listed in ``never_executed`` instead.

Each classified test carries its exact pass rate (``passed / executed``), a
flip rate (status changes between consecutive executed runs divided by the
number of gaps, used as the flakiness ranking) and the nearest-rank p95 of
its executed durations. Triage output is ranked by flip rate, then failure
count, then identifier, and is rendered as sorted JSON or a Markdown table.

XML is parsed by :func:`repo_ready.junit_parser.parse_junit_xml`, which rejects
DOCTYPE/ENTITY payloads before any parsing takes place.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class TestFlakiness:
    """The aggregated outcome history of one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flip_rate: float
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        """Return the test as a plain dict."""
        return asdict(self)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked flakiness results across all analysed CI runs."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return the report as a plain dict with JSON-ready values."""
        return {
            "run_count": self.run_count,
            "tests": [test.to_dict() for test in self.tests],
            "never_executed": list(self.never_executed),
        }

    def to_json(self) -> str:
        """Return the report as JSON with sorted keys."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    def to_markdown(self) -> str:
        """Return the ranked triage table as Markdown."""
        lines = [
            "# Flakiness triage",
            "",
            f"Runs analysed: {self.run_count}",
            "",
            "| Rank | Test | Classification | Executed | Passed | Failed "
            "| Skipped | Pass rate | Flip rate | p95 duration (s) |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for rank, test in enumerate(self.tests, start=1):
            name = test.identifier.replace("\n", " ").replace("|", "\\|")
            lines.append(
                f"| {rank} | {name} | {test.classification} | {test.executed} "
                f"| {test.passed} | {test.failed} | {test.skipped} "
                f"| {test.pass_rate:.4f} | {test.flip_rate:.4f} "
                f"| {test.duration_p95:.4f} |"
            )
        if self.never_executed:
            lines.extend(["", "Never executed (skipped in every run): "
                          + ", ".join(self.never_executed)])
        return "\n".join(lines) + "\n"


@dataclass
class _Track:
    """Mutable per-test accumulator used while reading runs in order."""

    statuses: list[str]
    durations: list[float]
    skipped: int = 0


def _seconds(raw: str | None) -> float | None:
    """Return a finite, non-negative ``time`` attribute, else ``None``."""
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _durations(xml_text: str) -> list[float | None]:
    """Return each ``<testcase>`` duration in report order.

    Must only be called on text that :func:`parse_junit_xml` has accepted, so
    the document is known to be well-formed and free of DOCTYPE declarations.
    """
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return []
    root = ET.fromstring(text)
    return [
        _seconds(element.get("time"))
        for element in root.iter()
        if element.tag.rsplit("}", 1)[-1] == "testcase"
    ]


def _p95(values: list[float]) -> float:
    """Return the nearest-rank 95th percentile, or 0.0 for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n), 1-based
    return ordered[rank - 1]


def _classify(statuses: list[str]) -> str:
    """Classify a non-empty sequence of executed PASSED/FAILED statuses."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if all(status == PASSED for status in statuses[:first_failure]) and all(
        status == FAILED for status in statuses[first_failure:]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate ordered JUnit XML runs into a :class:`FlakinessReport`.

    ``runs`` is a sequence of JUnit XML documents, oldest run first. An empty
    sequence, or runs without any ``<testcase>``, yield an empty report.

    Raises:
        TypeError: if ``runs`` is a string or not a sequence, or an item is
            not a string.
        ValueError: if any run declares a DOCTYPE/ENTITY or is not well-formed
            XML. The message never includes document content.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML strings")

    tracks: dict[str, _Track] = {}
    for xml_text in runs:
        summary = parse_junit_xml(xml_text)  # enforces DOCTYPE/ENTITY rejection
        durations = _durations(xml_text)
        for case, seconds in zip(summary.cases, durations):
            track = tracks.setdefault(case.identifier, _Track([], []))
            if case.status == SKIPPED:
                track.skipped += 1
                continue
            track.statuses.append(case.status)
            if seconds is not None:
                track.durations.append(seconds)

    ranked: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier in sorted(tracks):
        track = tracks[identifier]
        if not track.statuses:
            never_executed.append(identifier)
            continue
        statuses = track.statuses
        executed = len(statuses)
        passed = statuses.count(PASSED)
        transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        ranked.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(statuses),
                executed=executed,
                passed=passed,
                failed=statuses.count(FAILED),
                skipped=track.skipped,
                pass_rate=passed / executed,
                flip_rate=transitions / (executed - 1) if executed > 1 else 0.0,
                duration_p95=_p95(track.durations),
            )
        )

    ranked.sort(key=lambda test: (-test.flip_rate, -test.failed, test.identifier))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(ranked),
        never_executed=tuple(never_executed),
    )
