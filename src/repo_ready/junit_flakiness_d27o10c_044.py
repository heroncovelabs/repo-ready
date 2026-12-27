"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run's JUnit XML report is parsed with :mod:`xml.etree.ElementTree`.
Documents are fed to an :class:`~xml.etree.ElementTree.XMLParser` whose target
refuses the ``<!DOCTYPE>`` event.  That event is the only place where entities
can be declared, so the parser itself rejects every DTD (internal, external,
ENTITY declarations, and encodings such as UTF-16 with or without a byte order
mark) before any entity can be defined or expanded.  Nothing is decided by
searching the raw bytes or text.

Runs are supplied in CI order.  For every test identifier the executed
outcomes (``passed``/``failed``; ``skipped`` never counts as either) are
classified as:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed by one or more failures
  (the test regressed and did not recover);
- ``flaky``: any other mix of passes and failures.

Tests that were only ever skipped have no executed outcome to classify and
are listed separately as ``skipped_only``.

Reports are rendered as sorted-key JSON and as a Markdown triage table, both
ranked by flakiness score (descending), then failed-run count (descending),
then identifier.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_SUITE_ROOTS = frozenset({"testsuites", "testsuite"})


class DoctypeRejectedError(ValueError):
    """Raised by the parser target when a document declares a DOCTYPE."""


class _RejectDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that fails the parse on the first DOCTYPE event."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise DoctypeRejectedError("JUnit XML with a DOCTYPE declaration is rejected")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` from a report: identifier, status and duration in seconds."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class RunReport:
    """The parsed cases of one CI run, in report order."""

    label: str
    cases: tuple[CaseResult, ...]


@dataclass(frozen=True)
class TestClassification:
    """Cross-run aggregate for one test identifier.

    ``pass_rate`` is ``passed_runs / executed_runs`` and ``duration_p95`` is the
    nearest-rank 95th percentile of the durations of the executed runs.
    ``flips`` counts adjacent executed outcomes that differ, and
    ``flakiness_score`` is ``flips / (executed_runs - 1)`` (0.0 for a single run).
    """

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: float
    flips: int
    flakiness_score: float
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every executed test across the ordered runs."""

    runs: tuple[str, ...]
    tests: tuple[TestClassification, ...]
    skipped_only: tuple[str, ...] = field(default=())

    def counts(self) -> dict[str, int]:
        """Number of tests in each classification, including zero counts."""
        return {name: sum(1 for t in self.tests if t.classification == name) for name in CLASSIFICATIONS}


def parse_junit_testsuites(source: str | bytes) -> tuple[CaseResult, ...]:
    """Parse a JUnit XML ``<testsuites>`` (or ``<testsuite>``) document.

    Every ``<testcase>`` is returned in document order, whatever its nesting;
    XML namespaces are ignored.  A case with a ``<failure>`` or ``<error>``
    child is ``failed``, one with a ``<skipped>`` child is ``skipped``, and any
    other case is ``passed``.  A missing ``time`` attribute means 0.0 seconds.

    Raises:
        TypeError: if ``source`` is neither ``str`` nor ``bytes``.
        ValueError: for an empty document, a DOCTYPE declaration (any entity
            payload included), malformed XML, an unexpected root element, or a
            non-finite or negative ``time``.  Messages never echo document text.
    """
    if isinstance(source, (bytes, bytearray)):
        data: str | bytes = bytes(source)
        if not data.strip():
            raise ValueError("empty JUnit XML document")
    elif isinstance(source, str):
        data = source
        if not data.strip():
            raise ValueError("empty JUnit XML document")
    else:
        raise TypeError("source must be str or bytes")

    parser = ET.XMLParser(target=_RejectDoctypeBuilder())
    try:
        parser.feed(data)
        root = parser.close()
    except DoctypeRejectedError:
        raise ValueError("JUnit XML with a DOCTYPE declaration is rejected") from None
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None

    if _local_name(root.tag) not in _SUITE_ROOTS:
        raise ValueError("JUnit XML root element must be testsuites or testsuite")

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def load_run(label: str, source: str | bytes) -> RunReport:
    """Parse one CI run's JUnit XML under ``label``."""
    if not isinstance(label, str) or not label:
        raise ValueError("run label must be a non-empty string")
    return RunReport(label=label, cases=parse_junit_testsuites(source))


def classify_runs(runs: Sequence[RunReport]) -> FlakinessReport:
    """Classify every test across ``runs``, which must be in CI order.

    Within one run, a test that appears several times is failed if any
    occurrence failed, otherwise passed if any occurrence passed, otherwise
    skipped; its duration is the sum of its occurrences.
    """
    ordered = tuple(runs)
    per_test: dict[str, list[tuple[str, float]]] = {}
    for run in ordered:
        for identifier, status, duration in _run_outcomes(run):
            per_test.setdefault(identifier, []).append((status, duration))

    classified: list[TestClassification] = []
    skipped_only: list[str] = []
    for identifier in sorted(per_test):
        history = per_test[identifier]
        executed = [(status, duration) for status, duration in history if status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        classified.append(_classify_test(identifier, history, executed))

    classified.sort(key=lambda t: (-t.flakiness_score, -t.failed_runs, t.identifier))
    return FlakinessReport(
        runs=tuple(run.label for run in ordered),
        tests=tuple(classified),
        skipped_only=tuple(skipped_only),
    )


def _run_outcomes(run: RunReport) -> list[tuple[str, str, float]]:
    """Collapse duplicate identifiers within one run; sorted by identifier."""
    status_by_id: dict[str, str] = {}
    duration_by_id: dict[str, float] = {}
    for case in run.cases:
        previous = status_by_id.get(case.identifier)
        if previous is None or _rank(case.status) > _rank(previous):
            status_by_id[case.identifier] = case.status
        duration_by_id[case.identifier] = duration_by_id.get(case.identifier, 0.0) + case.duration
    return [
        (identifier, status_by_id[identifier], duration_by_id[identifier])
        for identifier in sorted(status_by_id)
    ]


def _rank(status: str) -> int:
    """Precedence inside one run: failed beats passed beats skipped."""
    return {SKIPPED: 0, PASSED: 1, FAILED: 2}[status]


def _classify_test(
    identifier: str,
    history: list[tuple[str, float]],
    executed: list[tuple[str, float]],
) -> TestClassification:
    statuses = [status for status, _ in executed]
    executed_count = len(statuses)
    passed_count = statuses.count(PASSED)
    failed_count = statuses.count(FAILED)
    flips = sum(1 for before, after in zip(statuses, statuses[1:]) if before != after)

    if failed_count == 0:
        classification = STABLE_PASS
    elif passed_count == 0:
        classification = STABLE_FAIL
    elif _is_regression(statuses):
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestClassification(
        identifier=identifier,
        classification=classification,
        executed_runs=executed_count,
        passed_runs=passed_count,
        failed_runs=failed_count,
        skipped_runs=sum(1 for status, _ in history if status == SKIPPED),
        pass_rate=passed_count / executed_count,
        flips=flips,
        flakiness_score=(flips / (executed_count - 1)) if executed_count > 1 else 0.0,
        duration_p95=_nearest_rank_p95([duration for _, duration in executed]),
    )


def _is_regression(statuses: list[str]) -> bool:
    """True when the outcomes are passes followed only by failures (P+ F+)."""
    first_failure = statuses.index(FAILED)
    return (
        first_failure > 0
        and all(status == PASSED for status in statuses[:first_failure])
        and all(status == FAILED for status in statuses[first_failure:])
    )


def _nearest_rank_p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile: the value at rank ceil(0.95 * n)."""
    ordered = sorted(values)
    rank = math.ceil(95 * len(ordered) / 100)
    return ordered[max(rank, 1) - 1]


def to_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic, sorted-key JSON."""
    payload = {
        "runs": list(report.runs),
        "summary": report.counts(),
        "tests": [
            {
                "classification": test.classification,
                "duration_p95": test.duration_p95,
                "executed_runs": test.executed_runs,
                "failed_runs": test.failed_runs,
                "flakiness_score": test.flakiness_score,
                "flips": test.flips,
                "identifier": test.identifier,
                "pass_rate": test.pass_rate,
                "passed_runs": test.passed_runs,
                "rank": rank,
                "skipped_runs": test.skipped_runs,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def to_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table ranked like the JSON output."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs (in order): {len(report.runs)}",
        "",
        "| Rank | Test | Classification | Executed | Passed | Failed | Skipped | "
        "Pass rate | Flips | Flakiness | p95 (s) |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            "| {rank} | {name} | {cls} | {ex} | {pa} | {fa} | {sk} | {rate:.4f} | "
            "{flips} | {flaky:.4f} | {p95:.3f} |".format(
                rank=rank,
                name=_cell(test.identifier),
                cls=test.classification,
                ex=test.executed_runs,
                pa=test.passed_runs,
                fa=test.failed_runs,
                sk=test.skipped_runs,
                rate=test.pass_rate,
                flips=test.flips,
                flaky=test.flakiness_score,
                p95=test.duration_p95,
            )
        )
    if report.skipped_only:
        lines.extend(["", "Skipped in every run (not classified):", ""])
        lines.extend(f"- {_cell(name)}" for name in report.skipped_only)
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_result(element: ET.Element) -> CaseResult:
    name = (element.get("name") or "").strip()
    classname = (element.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in element}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier=identifier, status=status, duration=_duration(element))


def _duration(element: ET.Element) -> float:
    raw = element.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time attribute is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be finite and non-negative")
    return value


__all__ = [
    "CLASSIFICATIONS",
    "CaseResult",
    "DoctypeRejectedError",
    "FLAKY",
    "FAILED",
    "FlakinessReport",
    "NEWLY_REGRESSED",
    "PASSED",
    "RunReport",
    "SKIPPED",
    "STABLE_FAIL",
    "STABLE_PASS",
    "TestClassification",
    "classify_runs",
    "load_run",
    "parse_junit_testsuites",
    "to_json",
    "to_markdown",
]
