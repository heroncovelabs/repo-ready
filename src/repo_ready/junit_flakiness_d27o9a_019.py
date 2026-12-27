"""Aggregate JUnit XML from ordered CI runs and classify flaky tests.

Each run is one JUnit XML document.  Every ``<testcase>`` is an observation
with an outcome (passed, failed or skipped) and an optional ``time``
attribute in seconds.  Runs are given in chronological order and the
classification of a test depends only on its executed outcomes (skipped
observations are ignored):

* ``stable_pass``: every executed outcome passed.
* ``stable_fail``: every executed outcome failed.
* ``newly_regressed``: every executed outcome before the last one passed, and
  the last executed outcome failed.
* ``flaky``: outcomes mix passes and failures in any other way.

A test whose observations are all skipped has no executed outcome and is
listed separately as ``skipped_only`` instead of being classified.

XML is parsed with :mod:`xml.etree.ElementTree`.  Documents carrying a
``<!DOCTYPE>`` declaration are rejected before parsing so no entities are
defined or expanded.  Failure messages and other free text are dropped.
"""

from __future__ import annotations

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
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)


@dataclass(frozen=True)
class CaseResult:
    """One test-case observation from a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated classification of one test across all runs.

    ``pass_rate`` is ``passed / executed`` and ``flakiness`` is
    ``min(passed, failed) / executed``, where ``executed`` counts passed and
    failed observations only.  ``duration_p95`` is the nearest-rank 95th
    percentile of the durations of executed observations.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Result of classifying a series of runs.

    ``tests`` is ranked by flakiness (highest first), then failure count
    (highest first), then identifier.
    """

    __test__ = False  # not a pytest test class

    runs: int
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...]

    def count(self, classification: str) -> int:
        """Number of tests with the given classification."""
        return sum(1 for test in self.tests if test.classification == classification)


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(testcase: ET.Element) -> float:
    """Read the optional ``time`` attribute; reject negative or non-finite values."""
    raw = testcase.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid testcase time {raw.strip()!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"testcase time must be finite and >= 0, got {raw.strip()!r}")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _duration(testcase))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test-case observations, in order.

    Namespaces are ignored and nesting under ``<testsuites>``/``<testsuite>``
    is unrestricted.  Empty or whitespace-only input yields no observations.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document has a DOCTYPE, is not well-formed, or has
            a ``time`` attribute that is negative, non-finite or not a number.
            Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DOCTYPE_RE.match(text):
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in integer arithmetic
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify an ordered sequence of executed (passed/failed) statuses."""
    failed = statuses.count(FAILED)
    if failed == 0:
        return STABLE_PASS
    if failed == len(statuses):
        return STABLE_FAIL
    if statuses[-1] == FAILED and all(s == PASSED for s in statuses[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def _history(identifier: str, observations: Sequence[CaseResult]) -> TestHistory | None:
    """Build the history of one test, or ``None`` if it has no executed outcome."""
    executed = [obs for obs in observations if obs.status != SKIPPED]
    skipped = len(observations) - len(executed)
    if not executed:
        return None
    statuses = [obs.status for obs in executed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    count = len(executed)
    return TestHistory(
        identifier=identifier,
        classification=_classify(statuses),
        executed=count,
        passed=passed,
        failed=failed,
        skipped=skipped,
        pass_rate=passed / count,
        flakiness=min(passed, failed) / count,
        duration_p95=_p95([obs.duration for obs in executed]),
    )


def classify_runs(runs: Sequence[str]) -> FlakinessReport:
    """Classify tests across ordered JUnit XML runs (oldest first).

    Raises:
        TypeError: if ``runs`` is not a sequence of strings (a bare string is
            rejected) or an element is not a string.
        ValueError: if ``runs`` is empty or any run is malformed (see
            :func:`parse_junit_run`).
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML strings")
    if not runs:
        raise ValueError("at least one run is required")
    for index, run in enumerate(runs):
        if not isinstance(run, str):
            raise TypeError(f"run {index} must be a str")

    by_test: dict[str, list[CaseResult]] = {}
    for run in runs:
        for case in parse_junit_run(run):
            by_test.setdefault(case.identifier, []).append(case)

    histories: list[TestHistory] = []
    skipped_only: list[str] = []
    for identifier in sorted(by_test):
        history = _history(identifier, by_test[identifier])
        if history is None:
            skipped_only.append(identifier)
        else:
            histories.append(history)

    histories.sort(key=lambda h: (-h.flakiness, -h.failed, h.identifier))
    return FlakinessReport(
        runs=len(runs),
        tests=tuple(histories),
        skipped_only=tuple(skipped_only),
    )


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Convert a report to plain data with deterministic key order."""
    return {
        "runs": report.runs,
        "counts": {name: report.count(name) for name in CLASSIFICATIONS},
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "executed": test.executed,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": round(test.pass_rate, 6),
                "flakiness": round(test.flakiness, 6),
                "duration_p95": round(test.duration_p95, 6),
            }
            for test in report.tests
        ],
    }


def report_to_json(report: FlakinessReport) -> str:
    """Serialize a report as JSON with sorted keys (deterministic output)."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape text for a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a report as a Markdown triage table ranked as in ``tests``."""
    lines = [
        f"# Flaky-test triage ({report.runs} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Flakiness | Failed | "
        "Executed | Skipped | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} | "
            f"{test.pass_rate:.4f} | {test.flakiness:.4f} | {test.failed} | "
            f"{test.executed} | {test.skipped} | {test.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines.append("")
        lines.append("Skipped in every run (not classified):")
        lines.extend(f"- {_md_cell(name)}" for name in report.skipped_only)
    return "\n".join(lines) + "\n"
