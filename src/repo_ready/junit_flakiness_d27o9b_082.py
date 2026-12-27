"""Multi-run JUnit XML aggregation with a deterministic flaky-test classifier.

Each CI run is one JUnit XML document (``str`` or ``bytes``).  Runs are given
in chronological order; that order is significant for classification.

Parsing
    Documents are parsed with :mod:`xml.etree.ElementTree` using an
    :class:`~xml.etree.ElementTree.XMLParser` whose target refuses DOCTYPE
    declarations inside the parser itself (``doctype()`` raises).  Entities
    can only be declared in a DOCTYPE, so no entity is ever defined or
    expanded.  This is decided by the parser, not by searching the bytes or
    text, so it also holds for UTF-16 documents with or without a byte order
    mark.  Error messages never include document content.

Classification (per test, over its executed outcomes in run order)
    Skipped outcomes are not executions and are ignored for classification
    and pass rates.  A test with no executed outcome is reported in
    ``skipped_only`` and is not classified.

    * ``stable_pass``      every executed outcome passed
    * ``stable_fail``      every executed outcome failed
    * ``newly_regressed``  passed for one or more runs, then failed in every
      later executed run (a clean ``P+ F+`` sequence)
    * ``flaky``            any other mixed sequence, i.e. the outcome changed
      back at least once (``F P``, ``P F P``, ...)

Metrics
    ``pass_rate`` is ``passed / executed`` (also reported as exact counts).
    ``flakiness`` is the flip rate: the number of adjacent executed outcomes
    that differ, divided by ``executed - 1`` (0.0 with fewer than two).
    ``p95_duration_s`` is the nearest-rank 95th percentile of the ``time``
    attribute over executed outcomes that carry one.

Ranking
    Tests are ranked by flakiness (descending), then failure count
    (descending), then identifier (ascending).
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Union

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
_PASS_RATE_DIGITS = 6
_METRIC_DIGITS = 6

JUnitSource = Union[str, bytes]


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that makes the parser reject any DOCTYPE declaration."""

    def doctype(self, name, pubid, system):  # noqa: D401 - parser callback
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome from a single run."""

    identifier: str
    status: str
    duration_s: float | None


@dataclass(frozen=True)
class TestVerdict:
    """Aggregated multi-run verdict for one test identifier."""

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    p95_duration_s: float | None
    rank: int


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_junit_runs`.

    ``tests`` is in rank order (rank 1 first).  ``skipped_only`` lists sorted
    identifiers that never executed in any run.
    """

    run_count: int
    tests: tuple[TestVerdict, ...]
    skipped_only: tuple[str, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, including zero entries."""
        return {
            name: sum(1 for test in self.tests if test.classification == name)
            for name in CLASSIFICATIONS
        }


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(
            "invalid testcase time attribute (not a number)"
        ) from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute (not finite/non-negative)")
    return value


def _case_status(testcase: ET.Element) -> str:
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def parse_junit_run(source: JUnitSource) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML document into case outcomes in report order.

    Every ``<testcase>`` is counted regardless of namespace or nesting under
    ``<testsuites>``/``<testsuite>``.  An empty suite (or no suites) yields no
    outcomes.  A case with a ``<failure>``/``<error>`` child failed, one with
    a ``<skipped>`` child was skipped, and any other case passed.

    Raises:
        TypeError: if ``source`` is neither ``str`` nor ``bytes``.
        ValueError: if the document has a DOCTYPE (entity payloads), is not
            well-formed, or has a non-numeric ``time`` attribute.
    """
    if not isinstance(source, (str, bytes)):
        raise TypeError("JUnit source must be str or bytes")

    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(source)
        root = parser.close()
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    results: list[CaseResult] = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(p for p in (classname, name) if p) or "<unnamed>"
        results.append(
            CaseResult(
                identifier=identifier,
                status=_case_status(element),
                duration_s=_parse_duration(element.get("time"), identifier),
            )
        )
    return tuple(results)


def _run_outcomes(run: tuple[CaseResult, ...]) -> dict[str, tuple[str, list[float]]]:
    """Collapse duplicate identifiers within one run.

    Failed wins over passed, passed over skipped.  Durations of duplicates
    are gathered for the p95 calculation.
    """
    priority = {FAILED: 2, PASSED: 1, SKIPPED: 0}
    outcomes: dict[str, tuple[str, list[float]]] = {}
    for case in run:
        status, durations = outcomes.get(case.identifier, (SKIPPED, []))
        if priority[case.status] > priority[status]:
            status = case.status
        if case.duration_s is not None and case.status != SKIPPED:
            durations.append(case.duration_s)
        outcomes[case.identifier] = (status, durations)
    return outcomes


def _classify(statuses: Sequence[str]) -> str:
    """Classify an ordered sequence of executed statuses (PASSED/FAILED)."""
    if all(s == PASSED for s in statuses):
        return STABLE_PASS
    if all(s == FAILED for s in statuses):
        return STABLE_FAIL
    first_fail = statuses.index(FAILED) if FAILED in statuses else len(statuses)
    prefix, suffix = statuses[:first_fail], statuses[first_fail:]
    if prefix and all(s == PASSED for s in prefix) and all(s == FAILED for s in suffix):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return round(ordered[rank - 1], _METRIC_DIGITS)


def analyze_junit_runs(runs: Sequence[JUnitSource]) -> FlakinessReport:
    """Aggregate JUnit XML documents from ordered CI runs.

    ``runs[0]`` is the oldest run and ``runs[-1]`` the newest.  Any malformed
    run makes the whole analysis raise (see :func:`parse_junit_run`).
    """
    parsed = [parse_junit_run(source) for source in runs]

    statuses: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    skipped: dict[str, int] = {}
    seen: set[str] = set()
    for run in parsed:
        for identifier, (status, run_durations) in _run_outcomes(run).items():
            seen.add(identifier)
            if status == SKIPPED:
                skipped[identifier] = skipped.get(identifier, 0) + 1
                continue
            statuses.setdefault(identifier, []).append(status)
            durations.setdefault(identifier, []).extend(run_durations)

    draft: list[dict[str, Any]] = []
    for identifier in sorted(seen):
        executed_statuses = statuses.get(identifier)
        if not executed_statuses:
            continue
        executed = len(executed_statuses)
        passed = executed_statuses.count(PASSED)
        failed = executed_statuses.count(FAILED)
        flips = sum(
            1 for a, b in zip(executed_statuses, executed_statuses[1:]) if a != b
        )
        flakiness = flips / (executed - 1) if executed > 1 else 0.0
        draft.append(
            {
                "identifier": identifier,
                "classification": _classify(executed_statuses),
                "executed": executed,
                "passed": passed,
                "failed": failed,
                "skipped": skipped.get(identifier, 0),
                "pass_rate": round(passed / executed, _PASS_RATE_DIGITS),
                "flakiness": round(flakiness, _METRIC_DIGITS),
                "p95_duration_s": _p95(durations.get(identifier, [])),
            }
        )

    draft.sort(key=lambda d: (-d["flakiness"], -d["failed"], d["identifier"]))
    tests = tuple(
        TestVerdict(rank=index, **entry) for index, entry in enumerate(draft, start=1)
    )
    skipped_only = tuple(sorted(i for i in seen if i not in statuses))
    return FlakinessReport(run_count=len(parsed), tests=tests, skipped_only=skipped_only)


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Plain-dict form of the report; tests are in rank order."""
    return {
        "run_count": report.run_count,
        "classification_counts": report.counts(),
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": t.rank,
                "identifier": t.identifier,
                "classification": t.classification,
                "executed": t.executed,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": t.pass_rate,
                "flakiness": t.flakiness,
                "p95_duration_s": t.p95_duration_s,
            }
            for t in report.tests
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON (sorted keys, fixed indentation, trailing newline)."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(value: object) -> str:
    text = " ".join(str(value).split())
    return text.replace("|", "\\|")


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table in rank order (most flaky / failing first)."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Rank | Test | Class | Executed | Passed | Failed | Skipped "
        "| Pass rate | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in report.tests:
        p95 = "" if t.p95_duration_s is None else f"{t.p95_duration_s:.6f}"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(t.rank),
                    _md_cell(t.identifier),
                    t.classification,
                    str(t.executed),
                    str(t.passed),
                    str(t.failed),
                    str(t.skipped),
                    f"{t.pass_rate:.6f}",
                    f"{t.flakiness:.6f}",
                    p95,
                ]
            )
            + " |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run (not classified):", ""]
        lines += [f"- {_md_cell(name)}" for name in report.skipped_only]
    return "\n".join(lines) + "\n"
