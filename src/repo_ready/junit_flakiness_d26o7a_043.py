"""Aggregate JUnit XML from ordered CI runs into a deterministic flakiness report.

Each run is a JUnit XML document.  Documents are parsed through
:func:`repo_ready.junit_parser.parse_junit_xml`, which rejects ``<!DOCTYPE>``
payloads (and therefore any ``<!ENTITY>`` definitions) before
:mod:`xml.etree.ElementTree` is invoked.

Per test, the executed outcomes (passed or failed; skipped runs are ignored)
are read in run order and classified as:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: every earlier executed run passed and the latest one failed;
- ``flaky``: any other mix of passes and failures.

Tests that were only ever skipped have no pass/fail evidence and are listed
separately in ``skipped_only`` rather than classified.

Tests are ranked by flip count (status changes between consecutive executed
runs), then failure count, then identifier.  Pass rates are rounded to four
decimal places; duration p95 uses the nearest-rank method on the observed
durations of executed runs.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from repo_ready.junit_parser import FAILED, PASSED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across the analysed runs."""

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    pass_rate: float
    flips: int
    p95_duration: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked flakiness results for a sequence of CI runs."""

    runs: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _duration(testcase: ET.Element) -> float:
    """Return the ``time`` attribute of a testcase in seconds (0.0 if absent)."""
    raw = testcase.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _run_outcomes(xml_text: str) -> list[tuple[str, str, float]]:
    """Return ``(identifier, status, duration)`` for each case in one run."""
    summary = parse_junit_xml(xml_text)
    if not summary.cases:
        return []
    # The document is well-formed and DOCTYPE-free at this point.
    root = ET.fromstring(xml_text.lstrip(_BOM))
    durations = [
        _duration(element)
        for element in root.iter()
        if isinstance(element.tag, str) and element.tag.rsplit("}", 1)[-1] == "testcase"
    ]
    return [
        (case.identifier, case.status, duration)
        for case, duration in zip(summary.cases, durations)
    ]


def _p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty list."""
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def _classify(statuses: list[str]) -> str:
    """Classify a non-empty chronological list of executed statuses."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    if statuses[-1] == FAILED and all(status == PASSED for status in statuses[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML documents given in chronological CI-run order.

    Raises:
        TypeError: if ``runs`` is not a sequence of strings.
        ValueError: if any document is malformed, carries a DOCTYPE, or has an
            invalid ``time`` attribute.  Messages never include document content.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML strings")
    documents = list(runs)

    history: dict[str, list[tuple[str, float]]] = {}
    for document in documents:
        for identifier, status, duration in _run_outcomes(document):
            history.setdefault(identifier, []).append((status, duration))

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        executed = [(s, d) for s, d in history[identifier] if s != "skipped"]
        if not executed:
            skipped_only.append(identifier)
            continue
        statuses = [status for status, _ in executed]
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(statuses),
                runs=len(executed),
                passed=passed,
                failed=failed,
                pass_rate=round(passed / len(executed), 4),
                flips=flips,
                p95_duration=_p95([duration for _, duration in executed]),
            )
        )

    tests.sort(key=lambda t: (-t.flips, -t.failed, t.identifier))
    return FlakinessReport(
        runs=len(documents),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def to_json(report: FlakinessReport) -> str:
    """Serialise a report to deterministic, key-sorted JSON."""
    payload = {
        "runs": report.runs,
        "tests": [asdict(test) for test in report.tests],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, sort_keys=True, indent=2)


def _md_cell(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def to_markdown(report: FlakinessReport) -> str:
    """Render a ranked triage table in Markdown."""
    lines = [
        f"# Flakiness triage ({report.runs} runs)",
        "",
        "| Rank | Test | Classification | Runs | Failures | Pass rate | Flips | p95 duration (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {test.runs} | {test.failed} | {test.pass_rate:.4f} "
            f"| {test.flips} | {test.p95_duration:.3f} |"
        )
    if report.skipped_only:
        lines.extend(["", "## Skipped only", ""])
        lines.extend(f"- {_md_cell(name)}" for name in report.skipped_only)
    return "\n".join(lines) + "\n"
