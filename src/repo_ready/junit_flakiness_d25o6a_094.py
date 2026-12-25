"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

Each CI run is a JUnit XML document.  :func:`parse_junit_run` turns one document
into per-case outcomes with durations.  :func:`analyze_runs` takes the documents
of several runs in CI order and classifies every test that executed at least
once as one of:

* ``stable_pass``: every executed run passed.
* ``stable_fail``: every executed run failed.
* ``newly_regressed``: every earlier executed run passed and the latest one failed.
* ``flaky``: any other mix of passes and failures.

Skipped runs are not executed and do not count towards any classification.
A test skipped in every run has no executed outcome and is left out of the
report; it is counted in ``never_executed``.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Documents carrying a
``<!DOCTYPE>`` declaration are rejected before parsing, so no entities are
defined or expanded.  Failure messages and other free text are dropped.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)


@dataclass(frozen=True)
class RunCase:
    """One test case outcome from a single run.

    ``duration`` is the ``time`` attribute in seconds (``0.0`` when absent).
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated history of one test across the analysed runs.

    ``pass_rate`` is ``passed_runs / executed_runs``; ``flip_rate`` is the share
    of adjacent executed run pairs whose outcome changed (``0.0`` with fewer
    than two executed runs).  ``duration_p95`` is the nearest-rank 95th
    percentile of the durations of the executed runs.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: float
    flip_rate: float
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classified histories ranked by flakiness, then failure count, then name."""

    __test__ = False  # not a pytest test class

    run_count: int
    never_executed: int
    tests: tuple[TestHistory, ...]

    def by_classification(self, classification: str) -> tuple[TestHistory, ...]:
        """Return the tests with the given classification, in ranked order."""
        return tuple(t for t in self.tests if t.classification == classification)


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    """Parse a JUnit ``time`` attribute; absent means ``0.0``."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"time attribute for test {identifier!r} must be >= 0")
    return value


def _run_case(testcase: ET.Element) -> RunCase:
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
    duration = _parse_duration(testcase.get("time"), identifier)
    return RunCase(identifier=identifier, status=status, duration=duration)


def parse_junit_run(xml_text: str) -> tuple[RunCase, ...]:
    """Parse one JUnit XML report into its test case outcomes.

    Every ``<testcase>`` element is read in document order whatever its nesting;
    XML namespaces are ignored.  A case with a ``<failure>`` or ``<error>`` child
    fails, one with a ``<skipped>`` child is skipped, otherwise it passes.
    Empty or whitespace-only input yields no cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document has a DOCTYPE, is malformed, or has an
            invalid ``time`` attribute.  Messages never include document content.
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
        _run_case(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_outcomes(cases: Iterable[RunCase]) -> dict[str, str]:
    """Collapse one run's cases to one status per identifier.

    A failure anywhere wins, then a pass, then a skip, so a repeated identifier
    in one run never counts twice.
    """
    rank = {FAILED: 2, PASSED: 1, SKIPPED: 0}
    outcomes: dict[str, str] = {}
    for case in cases:
        current = outcomes.get(case.identifier)
        if current is None or rank[case.status] > rank[current]:
            outcomes[case.identifier] = case.status
    return outcomes


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify the executed statuses (``passed``/``failed``) in CI order."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    if (
        len(statuses) >= 2
        and all(status == PASSED for status in statuses[:-1])
        and statuses[-1] == FAILED
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _history(
    identifier: str,
    statuses: Sequence[str],
    durations: Sequence[float],
    skipped_runs: int,
) -> TestHistory:
    """Build the history of one test from its executed statuses in CI order."""
    executed = len(statuses)
    passed = statuses.count(PASSED)
    flips = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    return TestHistory(
        identifier=identifier,
        classification=_classify(statuses),
        executed_runs=executed,
        passed_runs=passed,
        failed_runs=executed - passed,
        skipped_runs=skipped_runs,
        pass_rate=passed / executed,
        flip_rate=flips / (executed - 1) if executed > 1 else 0.0,
        duration_p95=_p95(durations),
    )


def analyze_runs(run_reports: Sequence[str]) -> FlakinessReport:
    """Classify tests across ordered JUnit XML runs.

    ``run_reports`` lists one JUnit XML document per CI run, oldest first.  Each
    test's executed outcomes (pass or fail, skips excluded) are taken in that
    order and classified as described in the module docstring.  The skipped
    count of a test is the number of runs where it was skipped.

    Tests that were never executed are excluded from ``tests`` and counted in
    ``never_executed``.  Tests are ranked by flip rate, then failed runs (both
    descending), then identifier.

    Raises:
        TypeError: if ``run_reports`` is a string or contains a non-string.
        ValueError: if no runs are given, or any run is malformed (see
            :func:`parse_junit_run`).
    """
    if isinstance(run_reports, str) or not isinstance(run_reports, Sequence):
        raise TypeError("run_reports must be a sequence of JUnit XML strings")
    if not run_reports:
        raise ValueError("at least one run report is required")

    statuses: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    skipped: dict[str, int] = {}
    identifiers: set[str] = set()
    for text in run_reports:
        cases = parse_junit_run(text)
        run_status = _run_outcomes(cases)
        run_duration: dict[str, float] = {}
        for case in cases:
            run_duration[case.identifier] = max(
                run_duration.get(case.identifier, 0.0), case.duration
            )
        identifiers.update(run_status)
        for name, status in run_status.items():
            if status == SKIPPED:
                skipped[name] = skipped.get(name, 0) + 1
                continue
            statuses.setdefault(name, []).append(status)
            durations.setdefault(name, []).append(run_duration[name])

    histories = [
        _history(name, statuses[name], durations[name], skipped.get(name, 0))
        for name in sorted(statuses)
    ]
    ranked = sorted(
        histories,
        key=lambda t: (-t.flip_rate, -t.failed_runs, t.identifier),
    )
    return FlakinessReport(
        run_count=len(run_reports),
        never_executed=len(identifiers) - len(statuses),
        tests=tuple(ranked),
    )


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serialisable dictionary of the report, in ranked order."""
    return {
        "run_count": report.run_count,
        "never_executed": report.never_executed,
        "counts": {
            classification: len(report.by_classification(classification))
            for classification in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
        },
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "executed_runs": test.executed_runs,
                "passed_runs": test.passed_runs,
                "failed_runs": test.failed_runs,
                "skipped_runs": test.skipped_runs,
                "pass_rate": test.pass_rate,
                "flip_rate": test.flip_rate,
                "duration_p95": test.duration_p95,
            }
            for test in report.tests
        ],
    }


def report_to_json(report: FlakinessReport) -> str:
    """Serialise the report as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flakiness, then failure count."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}. Never executed: {report.never_executed}.",
        "",
        "| Rank | Test | Classification | Pass rate | Flip rate | Failed runs "
        "| Skipped runs | p95 duration (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            "| {rank} | {name} | {cls} | {pass_rate:.4f} | {flip:.4f} "
            "| {failed} | {skipped} | {p95:.3f} |".format(
                rank=rank,
                name=_md_cell(test.identifier),
                cls=test.classification,
                pass_rate=test.pass_rate,
                flip=test.flip_rate,
                failed=test.failed_runs,
                skipped=test.skipped_runs,
                p95=test.duration_p95,
            )
        )
    return "\n".join(lines) + "\n"
