"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML report parsed with :mod:`xml.etree.ElementTree`.
Documents carrying a ``<!DOCTYPE>`` declaration are rejected before parsing so
no entities are defined or expanded.  Outcomes are aggregated across the runs
given in CI order and every test is classified as one of:

* ``stable_pass``: executed at least once and always passed;
* ``stable_fail``: executed at least once and always failed;
* ``newly_regressed``: passed in every earlier run in which it executed, and
  failed in the most recent run in which it executed (at least two runs);
* ``flaky``: any other mix of passed and failed executions.

Skipped executions are not counted as passes or failures.  A test that was
only ever skipped is left out of the report.  Pass rates are exact
:class:`fractions.Fraction` values; duration p95 uses the nearest-rank method.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_PASSED = "passed"
_FAILED = "failed"
_SKIPPED = "skipped"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class TestRecord:
    """One test case observed in one run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestClassification:
    """Aggregated history and classification of one test across runs."""

    identifier: str
    classification: str
    runs_executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flip_count: int
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classifications for every executed test, sorted by identifier."""

    run_count: int
    tests: tuple[TestClassification, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests in each classification, in a fixed key order."""
        return {
            name: sum(1 for test in self.tests if test.classification == name)
            for name in CLASSIFICATIONS
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    """Parse a JUnit ``time`` attribute; missing means zero seconds."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time for test {identifier!r}")
    return value


def _case_status(testcase: ET.Element) -> str:
    """Return passed, failed or skipped for one ``<testcase>`` element."""
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return _FAILED
    if child_tags & _SKIPPED_TAGS:
        return _SKIPPED
    return _PASSED


def _case_record(testcase: ET.Element) -> TestRecord:
    """Build a :class:`TestRecord` from one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
    duration = _parse_duration(testcase.get("time"), identifier)
    return TestRecord(identifier, _case_status(testcase), duration)


def parse_run_xml(xml_text: str) -> tuple[TestRecord, ...]:
    """Parse one JUnit XML run into records, one per ``<testcase>`` element.

    Namespaces are ignored and every nested ``<testcase>`` is counted.  Empty
    or whitespace-only input yields no records.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE, is malformed, or has a
            negative, non-finite or non-numeric ``time`` attribute.  Messages
            never include document content.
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
        _case_record(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; zero for an empty sequence."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify the ordered passed/failed statuses of one test (non-empty)."""
    if all(status == _PASSED for status in statuses):
        return STABLE_PASS
    if all(status == _FAILED for status in statuses):
        return STABLE_FAIL
    if (
        len(statuses) >= 2
        and all(status == _PASSED for status in statuses[:-1])
        and statuses[-1] == _FAILED
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _validate_runs(runs: object) -> list[str]:
    """Return the runs as a list of strings, rejecting malformed input."""
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of XML strings")
    texts = list(runs)
    for index, text in enumerate(texts):
        if not isinstance(text, str):
            raise TypeError(f"run {index} must be a str")
    return texts


def analyze_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML runs given in CI order and classify every test.

    ``runs`` is ordered oldest first; the last element is the most recent run.
    Only passed and failed executions count towards classification; a test
    executed in no run, or only skipped, is omitted.  Pass rate is
    ``passed / (passed + failed)``.  ``duration_p95`` is the nearest-rank 95th
    percentile of the durations of the executed (passed or failed) runs.
    ``flip_count`` is the number of adjacent executions whose status differs.

    Raises:
        TypeError: if ``runs`` is not a sequence of strings.
        ValueError: if any run is malformed (see :func:`parse_run_xml`).
    """
    texts = _validate_runs(runs)
    histories: dict[str, list[TestRecord]] = {}
    for text in texts:
        for record in parse_run_xml(text):
            histories.setdefault(record.identifier, []).append(record)

    tests: list[TestClassification] = []
    for identifier in sorted(histories):
        executed = [
            record
            for record in histories[identifier]
            if record.status != _SKIPPED
        ]
        if not executed:
            continue
        statuses = [record.status for record in executed]
        passed = statuses.count(_PASSED)
        failed = statuses.count(_FAILED)
        skipped = len(histories[identifier]) - len(executed)
        flips = sum(
            1 for before, after in zip(statuses, statuses[1:]) if before != after
        )
        tests.append(
            TestClassification(
                identifier=identifier,
                classification=_classify(statuses),
                runs_executed=len(executed),
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=Fraction(passed, len(executed)),
                flip_count=flips,
                duration_p95=_p95([record.duration for record in executed]),
            )
        )
    return FlakinessReport(run_count=len(texts), tests=tuple(tests))


def ranked(report: FlakinessReport) -> tuple[TestClassification, ...]:
    """Tests ranked most-flaky first.

    Order is by flip count, then failure count (both descending), then
    identifier ascending, so the ranking is fully deterministic.
    """
    return tuple(
        sorted(
            report.tests,
            key=lambda test: (-test.flip_count, -test.failed, test.identifier),
        )
    )


def _test_to_dict(test: TestClassification) -> dict[str, object]:
    """JSON-ready mapping for one classification."""
    return {
        "identifier": test.identifier,
        "classification": test.classification,
        "runs_executed": test.runs_executed,
        "passed": test.passed,
        "failed": test.failed,
        "skipped": test.skipped,
        "pass_rate": f"{test.pass_rate.numerator}/{test.pass_rate.denominator}",
        "flip_count": test.flip_count,
        "duration_p95": test.duration_p95,
    }


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON (sorted keys, tests by identifier)."""
    payload = {
        "run_count": report.run_count,
        "counts": report.counts(),
        "tests": [_test_to_dict(test) for test in report.tests],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def to_markdown(report: FlakinessReport) -> str:
    """Render a Markdown triage table ranked by flakiness and failure count."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Runs | Passed | Failed | Skipped "
        "| Pass rate | Flips | p95 (s) |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(ranked(report), start=1):
        lines.append(
            f"| {rank} | {test.identifier} | {test.classification} "
            f"| {test.runs_executed} | {test.passed} | {test.failed} "
            f"| {test.skipped} | {test.pass_rate.numerator}/{test.pass_rate.denominator} "
            f"| {test.flip_count} | {test.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
