"""Aggregate JUnit XML reports from ordered CI runs and classify flaky tests.

``analyze_runs`` takes JUnit XML reports, oldest run first, and classifies
every executed test as one of:

- ``stable_pass``: passed in every executed run;
- ``stable_fail``: failed in every executed run;
- ``newly_regressed``: passed in every run before a final, contiguous streak
  of failures (at least one earlier pass);
- ``flaky``: any other mix of passes and failures.

Skipped outcomes are not executed and do not count towards pass rates.  A
test that was only ever skipped has no verdict and is listed in
``skipped_only`` instead.

``pass_rate`` is ``passed / executed``.  ``duration_p95`` is the nearest-rank
95th percentile of the ``time`` attribute over executed runs.
``flip_rate`` is the share of consecutive executed run pairs whose outcome
changed; it is the flakiness score used for ranking.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Any report containing
a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing, so no
entities are ever defined or expanded.

``to_json`` and ``to_markdown`` render a report deterministically.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_UNSAFE_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


@dataclass(frozen=True)
class TestTrend:
    """Cross-run statistics and classification for one test."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    duration_p95: float
    flip_rate: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests, ranked by flakiness then failure count."""

    __test__ = False  # not a pytest test class

    runs: int
    tests: tuple[TestTrend, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _identifier(testcase: ET.Element) -> str:
    """Return ``classname.name`` for a ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    return ".".join(part for part in (classname, name) if part) or "<unnamed>"


def _duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _parse_run(xml_text: str) -> list[tuple[str, str, float]]:
    """Return ``(identifier, status, duration)`` for each testcase in a report.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the report declares a DOCTYPE or ENTITY, is malformed,
            or has an invalid ``time`` attribute.  Messages never include
            document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("each run must be a str")
    text = xml_text.lstrip(_BOM)
    if _UNSAFE_DECL_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")
    if not text.strip():
        return []
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    outcomes: list[tuple[str, str, float]] = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        child_tags = {_local_name(child.tag) for child in element}
        if child_tags & _FAILURE_TAGS:
            status = FAILED
        elif child_tags & _SKIPPED_TAGS:
            status = SKIPPED
        else:
            status = PASSED
        outcomes.append((_identifier(element), status, _duration(element.get("time"))))
    return outcomes


def _p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile; zero for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in integer arithmetic
    return ordered[rank - 1]


def _classify(statuses: list[str]) -> str:
    """Classify the executed statuses of one test, oldest first."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    streak = 0
    for status in reversed(statuses):
        if status != FAILED:
            break
        streak += 1
    if 0 < streak < len(statuses) and all(
        status == PASSED for status in statuses[: len(statuses) - streak]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML reports from ordered CI runs and classify each test.

    ``runs`` is ordered oldest first.  An empty sequence yields an empty report.

    Raises:
        TypeError: if ``runs`` is not a sequence of strings.
        ValueError: if any report is rejected by the JUnit parser.
    """
    if isinstance(runs, str) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML strings")

    statuses: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    skipped: dict[str, int] = {}
    for run in runs:
        for identifier, status, duration in _parse_run(run):
            if status == SKIPPED:
                skipped[identifier] = skipped.get(identifier, 0) + 1
                continue
            statuses.setdefault(identifier, []).append(status)
            durations.setdefault(identifier, []).append(duration)

    trends: list[TestTrend] = []
    for identifier in sorted(statuses):
        history = statuses[identifier]
        executed = len(history)
        passed = history.count(PASSED)
        failed = executed - passed
        transitions = sum(1 for a, b in zip(history, history[1:]) if a != b)
        flip_rate = transitions / (executed - 1) if executed > 1 else 0.0
        trends.append(
            TestTrend(
                identifier=identifier,
                classification=_classify(history),
                runs=executed,
                passed=passed,
                failed=failed,
                skipped=skipped.get(identifier, 0),
                pass_rate=passed / executed,
                duration_p95=_p95(durations[identifier]),
                flip_rate=flip_rate,
            )
        )

    trends.sort(key=lambda t: (-t.flip_rate, -t.failed, t.identifier))
    skipped_only = tuple(sorted(set(skipped) - set(statuses)))
    return FlakinessReport(
        runs=len(runs), tests=tuple(trends), skipped_only=skipped_only
    )


def to_json(report: FlakinessReport) -> str:
    """Render a report as JSON with sorted keys and a trailing newline."""
    data = {
        "runs": report.runs,
        "skipped_only": list(report.skipped_only),
        "tests": [dataclasses.asdict(test) for test in report.tests],
    }
    return json.dumps(data, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a report as a Markdown triage table, ranked like the JSON output."""
    lines = [
        "| Rank | Test | Classification | Runs | Pass rate | p95 (s) | Failed | Flip rate |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_cell(test.identifier)} | {test.classification} "
            f"| {test.runs} | {test.pass_rate:.4f} | {test.duration_p95:.3f} "
            f"| {test.failed} | {test.flip_rate:.4f} |"
        )
    if not report.tests:
        lines.append("| - | _No executed tests._ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines.append("")
        lines.append("Skipped only (no verdict): " + ", ".join(
            _cell(name) for name in report.skipped_only
        ))
    return "\n".join(lines) + "\n"
