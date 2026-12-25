"""Classify tests as stable or flaky across ordered JUnit XML CI runs.

Each run is a JUnit XML document, given oldest first.  Outcomes are read with
:func:`repo_ready.junit_parser.parse_junit_xml`, so DOCTYPE/ENTITY payloads are
rejected before any entity handling takes place.  Skipped cases are ignored
for classification and pass rates; a test skipped in every run is reported
separately as ``skipped_only``.

Classification of the executed (passed/failed) outcomes, in run order:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: passes followed by failures (one transition, at least
  one pass before it);
- ``flaky``: any other mix of passes and failures.

``duration_p95`` uses the nearest-rank method over the executed runs.
Tests are ranked by flip count, then failure count, then identifier.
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
class CaseRecord:
    """One test case outcome from one run, with its duration in seconds."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test over the executed (non-skipped) runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    pass_rate: float
    flips: int
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every test seen across the runs."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _duration(element: ET.Element) -> float:
    """Return the ``time`` attribute of a testcase; missing means 0.0."""
    raw = element.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time must be a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time must be a finite, non-negative number")
    return value


def parse_run_records(xml_text: str) -> tuple[CaseRecord, ...]:
    """Parse one JUnit XML run into case records in report order.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the XML is rejected (DOCTYPE, malformed, bad ``time``).
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    summary = parse_junit_xml(xml_text)  # rejects DOCTYPE/ENTITY payloads
    if not summary.cases:
        return ()
    root = ET.fromstring(xml_text.lstrip(_BOM))
    elements = [
        element
        for element in root.iter()
        if isinstance(element.tag, str)
        and element.tag.rsplit("}", 1)[-1] == "testcase"
    ]
    return tuple(
        CaseRecord(case.identifier, case.status, _duration(element))
        for case, element in zip(summary.cases, elements)
    )


def _flips(statuses: Sequence[str]) -> int:
    """Count adjacent outcome changes in an ordered status sequence."""
    return sum(1 for before, after in zip(statuses, statuses[1:]) if before != after)


def _classify(statuses: Sequence[str]) -> str:
    """Classify non-empty executed statuses (only PASSED/FAILED) in run order."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    if _flips(statuses) == 1 and statuses[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n), exact integer math
    return ordered[rank - 1]


def analyze_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Classify every test across ordered JUnit XML runs (oldest first).

    Raises:
        TypeError: if ``xml_texts`` is a string or contains a non-string.
        ValueError: if any run is rejected by :func:`parse_run_records`.
    """
    if isinstance(xml_texts, str):
        raise TypeError("xml_texts must be a sequence of str, not str")
    runs = [parse_run_records(xml_text) for xml_text in xml_texts]

    history: dict[str, list[CaseRecord]] = {}
    for run in runs:
        for record in run:
            history.setdefault(record.identifier, []).append(record)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier, records in history.items():
        executed = [record for record in records if record.status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        statuses = [record.status for record in executed]
        passed = statuses.count(PASSED)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(statuses),
                runs=len(executed),
                passed=passed,
                failed=statuses.count(FAILED),
                pass_rate=passed / len(executed),
                flips=_flips(statuses),
                duration_p95=_p95([record.duration for record in executed]),
            )
        )

    ranked = sorted(tests, key=lambda t: (-t.flips, -t.failed, t.identifier))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(ranked),
        skipped_only=tuple(sorted(skipped_only)),
    )


def to_json(report: FlakinessReport) -> str:
    """Serialize a report as JSON with sorted keys (tests in rank order)."""
    payload = {
        "run_count": report.run_count,
        "tests": [asdict(test) for test in report.tests],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a ranked Markdown triage table."""
    lines = [
        "# JUnit flakiness triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Runs | Passed | Failed | Pass rate"
        " | Flips | p95 duration (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_cell(test.identifier)} | {test.classification} "
            f"| {test.runs} | {test.passed} | {test.failed} "
            f"| {test.pass_rate * 100:.2f}% | {test.flips} "
            f"| {test.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run: "
                  + ", ".join(_cell(name) for name in report.skipped_only)]
    return "\n".join(lines) + "\n"
