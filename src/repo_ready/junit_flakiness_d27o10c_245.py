"""Multi-run JUnit XML aggregation with a deterministic flaky-test classifier.

Each CI run is one JUnit XML document (``<testsuites>`` or ``<testsuite>``
root).  :func:`parse_junit_run` turns a document into a :class:`RunResult`;
:func:`aggregate_runs` folds ordered runs into per-test statistics and a
classification:

``stable_pass``
    every executed run passed;
``stable_fail``
    every executed run failed;
``newly_regressed``
    the history is passes followed by failures, and the latest executed run
    failed (the test broke and stayed broken);
``flaky``
    any other mix of passes and failures (intermittent or recovered).

Skipped results are not executions: they are excluded from pass rates and
classification.  A test that was only ever skipped is listed in
``skipped_only`` instead.

XML entities are never defined or expanded.  The parser is an
:class:`xml.etree.ElementTree.XMLParser` whose target refuses the
``doctype`` event, so the parser itself rejects any DOCTYPE (the only place
entities can be declared) in every encoding it recognises, including UTF-16
without a byte order mark.  Byte-level or text-level searches are not used.

Output is deterministic: :func:`to_json` uses sorted keys and
:func:`to_markdown` renders the same ranking.  Tests are ranked by flip rate
(share of consecutive executed runs whose outcome changed), then by failure
count, then by identifier.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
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
_WHITESPACE = " \t\r\n"


class XMLSecurityError(ValueError):
    """Raised when a JUnit document declares a DOCTYPE (entity payloads)."""


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that refuses the parser's DOCTYPE event."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise XMLSecurityError("JUnit XML with a DOCTYPE declaration is not supported")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome inside one run."""

    identifier: str
    status: str
    duration_s: float = 0.0


@dataclass(frozen=True)
class RunResult:
    """All ``<testcase>`` outcomes of one JUnit document, in report order."""

    cases: tuple[CaseResult, ...]


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across ordered runs."""

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: float
    flip_rate: float
    p95_duration_s: float
    total_duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "executed_runs": self.executed_runs,
            "passed_runs": self.passed_runs,
            "failed_runs": self.failed_runs,
            "skipped_runs": self.skipped_runs,
            "pass_rate": self.pass_rate,
            "flip_rate": self.flip_rate,
            "p95_duration_s": self.p95_duration_s,
            "total_duration_s": self.total_duration_s,
        }


@dataclass(frozen=True)
class AggregateReport:
    """Result of :func:`aggregate_runs`.

    ``tests`` is ranked for triage: highest flip rate first, then most
    failed runs, then identifier.  ``skipped_only`` is sorted by identifier.
    """

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...] = ()
    counts: Mapping[str, int] = field(default_factory=dict)


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _case_from_element(element: ET.Element) -> CaseResult:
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
    return CaseResult(
        identifier=identifier,
        status=status,
        duration_s=_parse_duration(element.get("time")),
    )


def parse_junit_run(document: Union[str, bytes]) -> RunResult:
    """Parse one JUnit XML document into a :class:`RunResult`.

    ``str`` and ``bytes`` are both accepted; bytes are handed to the parser
    unchanged so its own encoding detection applies.  An empty or
    whitespace-only document yields a run with no cases.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        XMLSecurityError: if the parser meets a DOCTYPE declaration.
        ValueError: if the document is malformed or a ``time`` attribute is
            not a finite, non-negative number.  Messages carry no document
            content.
    """
    if isinstance(document, str):
        if not document.strip(_WHITESPACE + "\ufeff"):
            return RunResult(cases=())
    elif isinstance(document, bytes):
        if not document.strip(b" \t\r\n"):
            return RunResult(cases=())
    else:
        raise TypeError("document must be str or bytes")

    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(document)
        root = parser.close()
    except XMLSecurityError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    cases = tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )
    return RunResult(cases=cases)


def _merge_duplicates(cases: Iterable[CaseResult]) -> dict[str, CaseResult]:
    """Combine repeated identifiers within one run: worst status, summed time."""
    rank = {PASSED: 0, SKIPPED: 1, FAILED: 2}
    merged: dict[str, CaseResult] = {}
    for case in cases:
        previous = merged.get(case.identifier)
        if previous is None:
            merged[case.identifier] = case
            continue
        status = max(previous.status, case.status, key=rank.__getitem__)
        merged[case.identifier] = CaseResult(
            identifier=case.identifier,
            status=status,
            duration_s=previous.duration_s + case.duration_s,
        )
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 when there are no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in integers
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed PASSED/FAILED outcomes."""
    if all(outcome == PASSED for outcome in outcomes):
        return STABLE_PASS
    if all(outcome == FAILED for outcome in outcomes):
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    regressed = (
        outcomes[-1] == FAILED
        and first_failure > 0
        and all(outcome == PASSED for outcome in outcomes[:first_failure])
        and all(outcome == FAILED for outcome in outcomes[first_failure:])
    )
    return NEWLY_REGRESSED if regressed else FLAKY


def aggregate_runs(runs: Sequence[RunResult]) -> AggregateReport:
    """Aggregate ordered CI runs (oldest first) into per-test statistics.

    A test absent from a run is simply not executed there.  Empty input
    yields an empty report.
    """
    history: dict[str, list[CaseResult]] = {}
    skipped_counts: dict[str, int] = {}
    for run in runs:
        for identifier, case in _merge_duplicates(run.cases).items():
            if case.status == SKIPPED:
                skipped_counts[identifier] = skipped_counts.get(identifier, 0) + 1
                history.setdefault(identifier, [])
            else:
                history.setdefault(identifier, []).append(case)

    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        executions = history[identifier]
        if not executions:
            skipped_only.append(identifier)
            continue
        outcomes = [case.status for case in executions]
        passed = outcomes.count(PASSED)
        failed = outcomes.count(FAILED)
        executed = len(outcomes)
        flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
        durations = [case.duration_s for case in executions]
        tests.append(
            TestStats(
                identifier=identifier,
                classification=_classify(outcomes),
                executed_runs=executed,
                passed_runs=passed,
                failed_runs=failed,
                skipped_runs=skipped_counts.get(identifier, 0),
                pass_rate=passed / executed,
                flip_rate=flips / (executed - 1) if executed > 1 else 0.0,
                p95_duration_s=_p95(durations),
                total_duration_s=sum(durations),
            )
        )

    tests.sort(key=lambda t: (-t.flip_rate, -t.failed_runs, t.identifier))
    counts = {name: 0 for name in CLASSIFICATIONS}
    for stats in tests:
        counts[stats.classification] += 1
    return AggregateReport(
        run_count=len(runs),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
        counts=counts,
    )


def aggregate_junit_documents(documents: Sequence[Union[str, bytes]]) -> AggregateReport:
    """Parse each JUnit document in CI order and aggregate them."""
    return aggregate_runs([parse_junit_run(document) for document in documents])


def report_to_dict(report: AggregateReport) -> dict[str, Any]:
    """Return a JSON-ready mapping; ``tests`` keeps the triage ranking."""
    return {
        "run_count": report.run_count,
        "counts": {name: report.counts.get(name, 0) for name in CLASSIFICATIONS},
        "tests": [stats.to_dict() for stats in report.tests],
        "skipped_only": list(report.skipped_only),
    }


def to_json(report: AggregateReport) -> str:
    """Serialise the report as deterministic JSON (sorted keys, 2-space indent)."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: AggregateReport) -> str:
    """Render a triage table ranked like :attr:`AggregateReport.tests`."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Executed | Passed | Failed | "
        "Pass rate | Flip rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(stats.identifier)} | {stats.classification} | "
            f"{stats.executed_runs} | {stats.passed_runs} | {stats.failed_runs} | "
            f"{stats.pass_rate:.4f} | {stats.flip_rate:.4f} | "
            f"{stats.p95_duration_s:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no classified tests_ | - | 0 | 0 | 0 | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run: " + ", ".join(
            _md_cell(name) for name in report.skipped_only
        )]
    return "\n".join(lines) + "\n"


__all__ = [
    "CLASSIFICATIONS",
    "FLAKY",
    "NEWLY_REGRESSED",
    "STABLE_FAIL",
    "STABLE_PASS",
    "AggregateReport",
    "CaseResult",
    "RunResult",
    "TestStats",
    "XMLSecurityError",
    "aggregate_junit_documents",
    "aggregate_runs",
    "parse_junit_run",
    "report_to_dict",
    "to_json",
    "to_markdown",
]
