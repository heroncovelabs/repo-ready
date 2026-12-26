"""Parse multi-run JUnit XML and classify tests across ordered CI runs.

:func:`parse_junit_run` turns one JUnit XML report into an ordered tuple of
:class:`CaseResult` values (identifier, status and duration in seconds).
XML is parsed with :mod:`xml.etree.ElementTree`; any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing
(fail-closed), so no entity is ever defined or expanded.

:func:`classify_runs` aggregates an ordered sequence of runs and classifies
every test that was executed at least once (skipped-only tests are left out):

* ``stable_pass``: every executed run passed.
* ``stable_fail``: every executed run failed.
* ``newly_regressed``: the executed history is passes followed by failures
  (at least one of each), so the test broke and stayed broken.
* ``flaky``: any other mixed history.

Skipped runs do not count towards the pass rate.  ``pass_rate`` is
``passed / executed``; ``duration_p95`` is the nearest-rank 95th percentile
of the durations of executed runs.  ``transitions`` counts status changes
between consecutive executed runs and is the flakiness rank key.

:func:`to_dict`, :func:`to_json` and :func:`to_markdown` render a report
deterministically: tests are sorted by identifier in the dictionary and
ranked by (transitions, failed count, identifier) in the triage table.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_STATUS_PRIORITY = {FAILED: 2, PASSED: 1, SKIPPED: 0}


@dataclass(frozen=True)
class CaseResult:
    """One test case outcome from one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestClassification:
    """Aggregated history of one test over the executed runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    duration_p95: float
    transitions: int


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every executed test across the ordered runs."""

    run_count: int
    tests: tuple[TestClassification, ...]

    @property
    def ranked(self) -> tuple[TestClassification, ...]:
        """Tests ordered most flaky first, then by failures, then identifier."""
        return tuple(
            sorted(
                self.tests,
                key=lambda t: (-t.transitions, -t.failed, t.identifier),
            )
        )

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, all four keys always present."""
        result = {name: 0 for name in CLASSIFICATIONS}
        for test in self.tests:
            result[test.classification] += 1
        return result


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    """Convert a JUnit ``time`` attribute to a finite, non-negative float."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"time attribute must be finite and >= 0 for {identifier!r}")
    return value


def _case_from_element(testcase: ET.Element) -> CaseResult:
    """Build a :class:`CaseResult` from one ``<testcase>`` element."""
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
    duration = _parse_duration(testcase.get("time"), identifier)
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case outcomes, in report order.

    Every ``<testcase>`` element counts, at any nesting depth; namespaces are
    ignored.  A case with a ``<failure>`` or ``<error>`` child is failed, one
    with a ``<skipped>`` child is skipped, and any other case passed.  The
    ``time`` attribute is the duration in seconds (missing means ``0.0``).

    Empty or whitespace-only input yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has a non-numeric, negative or non-finite
            ``time`` attribute.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_outcomes(run: Sequence[CaseResult]) -> dict[str, tuple[str, float]]:
    """Collapse one run to ``identifier -> (status, duration)``.

    A test that appears several times in one run takes its worst status
    (failed > passed > skipped) and the sum of its durations.
    """
    merged: dict[str, tuple[str, float]] = {}
    for case in run:
        status, duration = merged.get(case.identifier, (SKIPPED, 0.0))
        if _STATUS_PRIORITY[case.status] > _STATUS_PRIORITY[status]:
            status = case.status
        merged[case.identifier] = (status, duration + case.duration)
    return merged


def _nearest_rank_p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(identifier: str, history: Sequence[tuple[str, float]]) -> TestClassification:
    """Classify one test from its ``(status, duration)`` history, oldest first."""
    skipped = sum(1 for status, _ in history if status == SKIPPED)
    executed_history = [(s, d) for s, d in history if s != SKIPPED]
    statuses = [status for status, _ in executed_history]
    executed = len(statuses)
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and statuses[0] == PASSED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestClassification(
        identifier=identifier,
        classification=classification,
        executed=executed,
        passed=passed,
        failed=failed,
        skipped=skipped,
        pass_rate=passed / executed,
        duration_p95=_nearest_rank_p95([d for _, d in executed_history]),
        transitions=transitions,
    )


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Classify every executed test across ordered CI runs.

    ``runs`` is ordered oldest first; each run is a sequence of
    :class:`CaseResult`.  A test is classified only over runs in which it was
    executed (passed or failed); tests that were skipped in every run are
    omitted.  Skipped runs never count towards the pass rate.

    Raises:
        TypeError: if ``runs`` or a run is not a sequence, or a run holds an
            item that is not a :class:`CaseResult`.
        ValueError: if a case has an unknown status or a negative or
            non-finite duration.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of runs")
    per_run: list[dict[str, tuple[str, float]]] = []
    for run in runs:
        if isinstance(run, (str, bytes)) or not isinstance(run, Sequence):
            raise TypeError("each run must be a sequence of CaseResult")
        for case in run:
            if not isinstance(case, CaseResult):
                raise TypeError("each run must contain only CaseResult items")
            if case.status not in (PASSED, FAILED, SKIPPED):
                raise ValueError(f"unknown status {case.status!r}")
            if not math.isfinite(case.duration) or case.duration < 0:
                raise ValueError(
                    f"duration must be finite and >= 0 for {case.identifier!r}"
                )
        per_run.append(_run_outcomes(run))

    identifiers = sorted({ident for outcomes in per_run for ident in outcomes})
    tests: list[TestClassification] = []
    for identifier in identifiers:
        history = [outcomes[identifier] for outcomes in per_run if identifier in outcomes]
        if all(status == SKIPPED for status, _ in history):
            continue
        tests.append(_classify(identifier, history))
    return FlakinessReport(run_count=len(per_run), tests=tuple(tests))


def to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-ready dict with tests sorted by identifier."""
    return {
        "run_count": report.run_count,
        "counts": report.counts(),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "executed": test.executed,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": test.pass_rate,
                "duration_p95": test.duration_p95,
                "transitions": test.transitions,
            }
            for test in sorted(report.tests, key=lambda t: t.identifier)
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flakiness, then failure count."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Executed | Pass rate | Failed "
        "| Duration p95 (s) | Transitions |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.ranked, start=1):
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {test.executed} | {test.pass_rate:.4f} | {test.failed} "
            f"| {test.duration_p95:.3f} | {test.transitions} |"
        )
    if not report.tests:
        lines.append("| - | (no executed tests) | - | 0 | - | 0 | - | 0 |")
    return "\n".join(lines) + "\n"


def parse_junit_runs(xml_texts: Sequence[str]) -> tuple[tuple[CaseResult, ...], ...]:
    """Parse ordered JUnit XML reports, one per CI run, oldest first.

    Each document is parsed with :func:`parse_junit_run`, so the same
    DOCTYPE/ENTITY rejection applies to every run.  The result can be passed
    straight to :func:`classify_runs`.

    Raises:
        TypeError: if ``xml_texts`` is a string or not a sequence, or an item
            is not a string.
        ValueError: if any document is rejected by :func:`parse_junit_run`.
    """
    if isinstance(xml_texts, (str, bytes)) or not isinstance(xml_texts, Sequence):
        raise TypeError("xml_texts must be a sequence of str")
    runs: list[tuple[CaseResult, ...]] = []
    for xml_text in xml_texts:
        if not isinstance(xml_text, str):
            raise TypeError("each report must be a str")
        runs.append(parse_junit_run(xml_text))
    return tuple(runs)
