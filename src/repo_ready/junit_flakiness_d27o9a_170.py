"""Aggregate JUnit XML from ordered CI runs and classify flaky tests.

``classify_runs`` takes JUnit XML documents in chronological order and groups
every ``<testcase>`` by its identifier (``classname.name``).  Skipped results
are not executions, so they are excluded from pass rates and classification;
a test that is only ever skipped is left out of the report.  Each remaining
test is assigned one category:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: passed for one or more runs, then failed in every run
  from that point on;
- ``flaky``: any other mix of passes and failures.

Each test also reports its exact pass rate, a flakiness score (the share of
consecutive executions whose outcome changed, between 0 and 1), and the p95
duration using the nearest-rank method.  Tests are ranked by flakiness, then
failure count, then identifier, so the output is deterministic.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing, so entities are never defined or expanded.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import asdict, dataclass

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
_REJECTED_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


@dataclass(frozen=True)
class JUnitCase:
    """One ``<testcase>`` from a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestClassification:
    """Aggregated outcomes and category for one test across runs.

    ``runs`` counts executions (passed or failed); ``skipped`` counts the
    runs in which the test was skipped and does not affect the rates.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    category: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    p95_duration: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classifications for all executed tests, ranked most flaky first."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestClassification, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(testcase: ET.Element) -> float:
    """Return the ``time`` attribute of a test case, or 0.0 when absent."""
    raw = (testcase.get("time") or "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid time attribute on <testcase>")
    return value


def _junit_case(testcase: ET.Element) -> JUnitCase:
    """Convert one ``<testcase>`` element into a :class:`JUnitCase`."""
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
    return JUnitCase(identifier=identifier, status=status, duration=_duration(testcase))


def parse_junit_cases(xml_text: str) -> tuple[JUnitCase, ...]:
    """Parse one JUnit XML document into its test cases, in report order.

    Empty or whitespace-only input yields no cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed XML, or has an invalid ``time`` attribute.  The
            message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _REJECTED_DECLARATION_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _junit_case(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _category(statuses: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed statuses in run order."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if first_failure > 0 and all(s == FAILED for s in statuses[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _flakiness(statuses: Sequence[str]) -> float:
    """Return the share of consecutive executions whose outcome changed."""
    if len(statuses) < 2:
        return 0.0
    changes = sum(a != b for a, b in zip(statuses, statuses[1:]))
    return changes / (len(statuses) - 1)


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def classify_runs(runs: Sequence[str]) -> FlakinessReport:
    """Classify every executed test across ordered JUnit XML runs.

    ``runs`` holds one JUnit XML document per CI run, oldest first.  A test
    absent from a run contributes nothing to that run.

    Raises:
        TypeError: if ``runs`` is a string or contains a non-string document.
        ValueError: as raised by :func:`parse_junit_cases`.
    """
    if isinstance(runs, str):
        raise TypeError("runs must be a sequence of JUnit XML strings, not a str")
    documents = list(runs)

    outcomes: dict[str, list[JUnitCase]] = {}
    for document in documents:
        for case in parse_junit_cases(document):
            outcomes.setdefault(case.identifier, []).append(case)

    classified: list[TestClassification] = []
    for identifier, cases in outcomes.items():
        executed = [case for case in cases if case.status != SKIPPED]
        if not executed:
            continue
        statuses = [case.status for case in executed]
        passed = statuses.count(PASSED)
        classified.append(
            TestClassification(
                identifier=identifier,
                category=_category(statuses),
                runs=len(executed),
                passed=passed,
                failed=statuses.count(FAILED),
                skipped=len(cases) - len(executed),
                pass_rate=passed / len(executed),
                flakiness=_flakiness(statuses),
                p95_duration=_p95([case.duration for case in executed]),
            )
        )

    ranked = sorted(
        classified, key=lambda test: (-test.flakiness, -test.failed, test.identifier)
    )
    return FlakinessReport(run_count=len(documents), tests=tuple(ranked))


def report_to_json(report: FlakinessReport) -> str:
    """Serialize a report as JSON with sorted keys and a trailing newline."""
    payload = {
        "run_count": report.run_count,
        "tests": [asdict(test) for test in report.tests],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _escape_cell(text: str) -> str:
    """Make free text safe for a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a report as a Markdown triage table, ranked most flaky first."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Category | Runs | Pass rate | Failures | Skipped "
        "| Flakiness | p95 duration (s) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.category} "
            f"| {test.runs} | {test.pass_rate:.4f} | {test.failed} "
            f"| {test.skipped} | {test.flakiness:.4f} | {test.p95_duration:.3f} |"
        )
    if not report.tests:
        lines.append("")
        lines.append("No executed tests.")
    return "\n".join(lines) + "\n"
