"""Aggregate JUnit XML from ordered CI runs and classify flaky tests.

Each run is a JUnit XML document parsed with :mod:`xml.etree.ElementTree`.
Documents containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

Per run, a test identifier (``classname.name``) is failed if any of its cases
failed, passed if any passed, and skipped otherwise.  Across the ordered runs
each test is classified from its executed (non-skipped) outcomes as:

- ``stable_pass``: always passed;
- ``stable_fail``: always failed;
- ``newly_regressed``: passed in every earlier executed run, failed in the last;
- ``flaky``: any other mix of passes and failures.

Tests that were only ever skipped are listed separately and not classified.
Pass rates are ``passed / executed``.  Duration p95 uses the nearest-rank
method over the executed runs.  Flakiness is the share of consecutive executed
runs whose outcome changed.  Output is sorted, so JSON and Markdown are
byte-for-byte deterministic for the same inputs.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import asdict, dataclass

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_PASSED = "passed"
_FAILED = "failed"
_SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_FORBIDDEN_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` element: identifier, outcome and duration in seconds."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated outcomes of one test across all ordered runs."""

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    duration_p95: float
    flakiness: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests (sorted by identifier) plus tests that never executed."""

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]

    def ranked(self) -> tuple[TestStats, ...]:
        """Tests ordered by flakiness, then failure count, then identifier."""
        return tuple(
            sorted(
                self.tests,
                key=lambda test: (-test.flakiness, -test.failed, test.identifier),
            )
        )

    def to_json(self) -> str:
        """Deterministic JSON with sorted keys."""
        payload = {
            "run_count": self.run_count,
            "tests": [asdict(test) for test in self.tests],
            "skipped_only": list(self.skipped_only),
        }
        return json.dumps(payload, sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """Triage table ranked by flakiness and failure count."""
        lines = [
            "| Rank | Test | Classification | Executed | Pass rate | Failed "
            "| Flakiness | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, test in enumerate(self.ranked(), start=1):
            name = test.identifier.replace("|", "\\|")
            lines.append(
                f"| {rank} | {name} | {test.classification} | {test.executed} "
                f"| {test.pass_rate * 100:.2f}% | {test.failed} "
                f"| {test.flakiness:.2f} | {test.duration_p95:.3f} |"
            )
        return "\n".join(lines) + "\n"


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_result(testcase: ET.Element) -> CaseResult:
    """Build a :class:`CaseResult` from one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = _FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = _SKIPPED
    else:
        status = _PASSED

    raw_time = testcase.get("time")
    duration = 0.0
    if raw_time is not None and raw_time.strip():
        try:
            duration = float(raw_time)
        except ValueError:
            raise ValueError("testcase time attribute is not a number") from None
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("testcase time attribute must be a finite, non-negative number")
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_cases(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into its ``<testcase>`` results.

    Empty or whitespace-only input and suites without test cases yield ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed, or has an invalid ``time`` attribute.  Messages never
            include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")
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


def _run_outcomes(cases: Sequence[CaseResult]) -> dict[str, tuple[str, float]]:
    """Collapse one run into ``identifier -> (status, duration)``."""
    outcomes: dict[str, tuple[str, float]] = {}
    for case in cases:
        status, duration = outcomes.get(case.identifier, (_SKIPPED, 0.0))
        if _FAILED in (status, case.status):
            status = _FAILED
        elif _PASSED in (status, case.status):
            status = _PASSED
        else:
            status = _SKIPPED
        outcomes[case.identifier] = (status, duration + case.duration)
    return outcomes


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes in run order."""
    if all(status == _PASSED for status in statuses):
        return STABLE_PASS
    if all(status == _FAILED for status in statuses):
        return STABLE_FAIL
    if (
        len(statuses) > 1
        and all(status == _PASSED for status in statuses[:-1])
        and statuses[-1] == _FAILED
    ):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML documents given in CI run order.

    Each element of ``runs`` is the XML text of one run; the first is the
    oldest.  A test absent from a run simply does not count for that run.

    Raises:
        TypeError: if ``runs`` is not a sequence of strings.
        ValueError: if any run is rejected by :func:`parse_junit_cases`.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML strings")

    history: dict[str, list[tuple[str, float]]] = {}
    for xml_text in runs:
        if not isinstance(xml_text, str):
            raise TypeError("each run must be a JUnit XML str")
        outcomes = _run_outcomes(parse_junit_cases(xml_text))
        for identifier, outcome in outcomes.items():
            history.setdefault(identifier, []).append(outcome)

    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        entries = history[identifier]
        executed = [entry for entry in entries if entry[0] != _SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        statuses = [status for status, _ in executed]
        passed = statuses.count(_PASSED)
        failed = statuses.count(_FAILED)
        transitions = sum(
            1 for before, after in zip(statuses, statuses[1:]) if before != after
        )
        tests.append(
            TestStats(
                identifier=identifier,
                classification=_classify(statuses),
                executed=len(statuses),
                passed=passed,
                failed=failed,
                skipped=len(entries) - len(executed),
                pass_rate=passed / len(statuses),
                duration_p95=_p95([duration for _, duration in executed]),
                flakiness=transitions / (len(statuses) - 1) if len(statuses) > 1 else 0.0,
            )
        )
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )
