"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report.  :func:`parse_junit_run` turns one report
into a tuple of :class:`CaseResult` values (identifier, status, duration).
:func:`classify_runs` takes the reports in CI order and classifies every test
identifier as one of:

* ``stable_pass`` - executed at least once and never failed;
* ``stable_fail`` - executed at least once and never passed;
* ``newly_regressed`` - passed in every earlier executed run and failed in
  the most recent executed run (a single clean transition to failure);
* ``flaky`` - mixed pass/fail outcomes that are not a clean regression.

Tests that were only ever skipped are not classified and are left out of the
report.  Within one run a test identifier that appears several times is
failed if any occurrence failed, otherwise passed if any occurrence passed,
otherwise skipped.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing a
``DOCTYPE`` or ``ENTITY`` declaration is rejected before parsing (fail
closed), and error messages never echo document content.

Output ordering is deterministic: tests are ranked by flakiness (descending),
then failed-run count (descending), then identifier (ascending).
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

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
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Fail closed: any DOCTYPE or ENTITY markup is refused, wherever it appears.
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` observation from a single run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestStability:
    """Aggregated multi-run statistics and classification for one test."""

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: float
    flakiness: float
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked stability entries plus per-classification counts."""

    run_count: int
    tests: tuple[TestStability, ...]
    counts: dict[str, int] = field(default_factory=dict)


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; missing means 0.0, negatives are rejected."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time attribute is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be a finite non-negative number")
    return value


def _case_from_element(testcase: ET.Element) -> CaseResult:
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
    return CaseResult(
        identifier=identifier,
        status=status,
        duration=_parse_duration(testcase.get("time")),
    )


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in report order.

    Empty or whitespace-only input yields an empty tuple.  Namespaces are
    ignored and ``<testcase>`` elements are collected at any nesting depth.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has a root other than ``testsuites`` or
            ``testsuite``, or has a missing/negative/non-numeric ``time``.
            Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be testsuites or testsuite")

    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_status_by_identifier(cases: Iterable[CaseResult]) -> dict[str, str]:
    """Collapse one run's cases to a status per identifier.

    Failed wins over passed, passed wins over skipped.
    """
    rank = {SKIPPED: 0, PASSED: 1, FAILED: 2}
    statuses: dict[str, str] = {}
    for case in cases:
        if case.status not in rank:
            raise ValueError(f"unknown case status: {case.status!r}")
        current = statuses.get(case.identifier)
        if current is None or rank[case.status] > rank[current]:
            statuses[case.identifier] = case.status
    return statuses


def _nearest_rank_p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    index = math.ceil(0.95 * len(ordered)) - 1
    return ordered[index]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify the executed (non-skipped) outcomes of one test, in run order."""
    passed = outcomes.count(PASSED)
    failed = outcomes.count(FAILED)
    if failed == 0:
        return STABLE_PASS
    if passed == 0:
        return STABLE_FAIL
    if outcomes[-1] == FAILED and all(status == PASSED for status in outcomes[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def _transitions(outcomes: Sequence[str]) -> int:
    """Count pass/fail changes between consecutive executed runs."""
    return sum(1 for before, after in zip(outcomes, outcomes[1:]) if before != after)


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate ordered CI runs and classify every executed test.

    ``runs`` holds one sequence of :class:`CaseResult` per CI run, oldest
    first.  Skipped occurrences are not counted as executions.  For each test:

    * ``executed_runs`` - runs in which it passed or failed;
    * ``pass_rate`` - ``passed_runs / executed_runs``;
    * ``flakiness`` - ``transitions / (executed_runs - 1)``, the share of
      consecutive executed runs whose outcome changed (0.0 if fewer than two);
    * ``duration_p95`` - nearest-rank 95th percentile of the durations of its
      executed occurrences (0.0 if none).

    Tests never executed are omitted.  Tests are ordered by flakiness
    (descending), failed runs (descending), then identifier (ascending).

    Raises:
        TypeError: if ``runs`` is not a sequence of sequences of CaseResult.
        ValueError: if a case has an unknown status or a negative/non-finite
            duration.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of run results")

    outcomes: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run in runs:
        if isinstance(run, (str, bytes)) or not isinstance(run, Sequence):
            raise TypeError("each run must be a sequence of CaseResult")
        for case in run:
            if not isinstance(case, CaseResult):
                raise TypeError("each run must contain only CaseResult values")
            if not math.isfinite(case.duration) or case.duration < 0:
                raise ValueError("case duration must be a finite non-negative number")
        statuses = _run_status_by_identifier(run)
        for identifier, status in statuses.items():
            if status == SKIPPED:
                continue
            outcomes.setdefault(identifier, []).append(status)
        for case in run:
            if case.status != SKIPPED:
                durations.setdefault(case.identifier, []).append(case.duration)

    tests: list[TestStability] = []
    for identifier, seq in outcomes.items():
        executed = len(seq)
        passed = seq.count(PASSED)
        failed = seq.count(FAILED)
        flakiness = _transitions(seq) / (executed - 1) if executed > 1 else 0.0
        tests.append(
            TestStability(
                identifier=identifier,
                classification=_classify(seq),
                executed_runs=executed,
                passed_runs=passed,
                failed_runs=failed,
                skipped_runs=len(runs) - executed,
                pass_rate=passed / executed,
                flakiness=flakiness,
                duration_p95=_nearest_rank_p95(durations[identifier]),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness, -t.failed_runs, t.identifier))
    counts = {name: 0 for name in CLASSIFICATIONS}
    for test in tests:
        counts[test.classification] += 1
    return FlakinessReport(run_count=len(runs), tests=tuple(tests), counts=counts)


def classify_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse each JUnit XML report in CI order and classify the results.

    Raises the same errors as :func:`parse_junit_run` for any bad report.
    """
    if isinstance(xml_texts, (str, bytes)) or not isinstance(xml_texts, Sequence):
        raise TypeError("xml_texts must be a sequence of str")
    return classify_runs([parse_junit_run(text) for text in xml_texts])


def report_to_json(report: FlakinessReport) -> str:
    """Serialize a report to deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "counts": {name: report.counts.get(name, 0) for name in CLASSIFICATIONS},
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "executed_runs": test.executed_runs,
                "passed_runs": test.passed_runs,
                "failed_runs": test.failed_runs,
                "skipped_runs": test.skipped_runs,
                "pass_rate": test.pass_rate,
                "flakiness": test.flakiness,
                "duration_p95": test.duration_p95,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _escape_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a report as a Markdown triage table, in ranked order."""
    lines = [
        f"# Flakiness triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Failed | Passed | Pass rate | "
        "Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
            f"| {test.failed_runs} | {test.passed_runs} | {test.pass_rate:.4f} "
            f"| {test.flakiness:.4f} | {test.duration_p95:.4f} |"
        )
    if not report.tests:
        lines.append("| - | (no executed tests) | - | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |")
    return "\n".join(lines) + "\n"
