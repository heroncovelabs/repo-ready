"""Parse JUnit XML from several ordered CI runs and classify flaky tests.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  The parser is given a
tree-builder target whose ``doctype()`` callback raises, so any ``<!DOCTYPE>``
declaration (the only place entities can be declared) is refused by the XML
parser itself.  This holds for every encoding the parser detects, including
UTF-16 without a byte order mark, so no text search is relied upon.

Each run contributes one status per test identifier (``classname.name``):

* ``failed`` if any instance failed or errored,
* otherwise ``passed`` if any instance passed,
* otherwise ``skipped``.

Classification uses only the executed outcomes (passed/failed) of a test, in
run order.  Skipped runs and runs where the test is absent are ignored:

* ``stable_pass``: every executed run passed;
* ``stable_fail``: every executed run failed;
* ``newly_regressed``: the executed history is ``passed``* followed by
  ``failed``+ (the test broke and stayed broken);
* ``flaky``: any other mix of passed and failed runs.

Tests with no executed run at all are reported as not executed and are not
classified.

``pass_rate`` is ``passed / executed``.  ``transitions`` counts changes between
consecutive executed outcomes and ``flakiness`` is ``transitions / (executed -
1)`` (0.0 with fewer than two executed runs).  ``duration_p95`` is the
nearest-rank 95th percentile of the durations of the executed runs that
recorded a valid ``time`` attribute.

Failure messages and captured output are not read, so they never reach the
report.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "STABLE_PASS",
    "STABLE_FAIL",
    "FLAKY",
    "NEWLY_REGRESSED",
    "UnsafeXMLError",
    "TestCase",
    "TestClassification",
    "FlakinessReport",
    "parse_junit_xml",
    "classify_runs",
    "analyze_junit_documents",
    "to_json",
    "to_markdown",
]

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


class UnsafeXMLError(ValueError):
    """Raised when a JUnit document declares a DOCTYPE (entity payloads)."""


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that makes the XML parser refuse any DOCTYPE declaration."""

    def doctype(self, name, pubid, system):  # noqa: D102 - parser callback
        raise UnsafeXMLError("JUnit XML must not contain a DOCTYPE declaration")


@dataclass(frozen=True)
class TestCase:
    """One ``<testcase>`` outcome.

    ``identifier`` is ``classname.name`` (or ``name`` alone without a class).
    ``status`` is ``passed``, ``failed`` or ``skipped``.  ``duration`` is the
    ``time`` attribute in seconds, or ``None`` when absent or invalid.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None = None


@dataclass(frozen=True)
class TestClassification:
    """Cross-run summary for one test identifier."""

    identifier: str
    classification: str
    history: tuple[str, ...]
    runs: int
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: float
    transitions: int
    flakiness: float
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests (sorted by identifier) plus tests never executed."""

    run_count: int
    tests: tuple[TestClassification, ...]
    not_executed: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_from_element(element: ET.Element) -> TestCase:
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

    duration: float | None = None
    raw_time = element.get("time")
    if raw_time is not None:
        try:
            value = float(raw_time)
        except ValueError:
            value = math.nan
        if math.isfinite(value) and value >= 0:
            duration = value
    return TestCase(identifier=identifier, status=status, duration=duration)


def parse_junit_xml(document: bytes | str) -> list[TestCase]:
    """Parse one JUnit XML document into its ``<testcase>`` outcomes.

    Accepts ``bytes`` (any encoding the XML parser detects, with or without a
    byte order mark) or ``str``.  Every ``<testcase>`` is returned in document
    order whatever its nesting; namespaces are ignored.  Empty or
    whitespace-only input and suites without cases yield an empty list.

    Raises:
        TypeError: if ``document`` is neither ``bytes`` nor ``str``.
        UnsafeXMLError: if the document contains a DOCTYPE declaration.
        ValueError: if the document is not well-formed XML.  The message does
            not include document content.
    """
    if isinstance(document, str):
        if not document.strip():
            return []
    elif isinstance(document, (bytes, bytearray)):
        if not bytes(document).strip():
            return []
        document = bytes(document)
    else:
        raise TypeError("document must be bytes or str")

    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(document)
        root = parser.close()
    except UnsafeXMLError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return [
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    ]


def _run_status(instances: Iterable[TestCase]) -> str:
    statuses = {case.status for case in instances}
    if FAILED in statuses:
        return FAILED
    if PASSED in statuses:
        return PASSED
    return SKIPPED


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) with integers
    return ordered[rank - 1]


def _classify(history: Sequence[str]) -> str:
    executed = [status for status in history if status in (PASSED, FAILED)]
    if all(status == PASSED for status in executed):
        return STABLE_PASS
    if all(status == FAILED for status in executed):
        return STABLE_FAIL
    # passed+ followed by failed+ : broke once and stayed broken.
    passes = 0
    while passes < len(executed) and executed[passes] == PASSED:
        passes += 1
    if passes >= 1 and all(status == FAILED for status in executed[passes:]):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[Iterable[TestCase]]) -> FlakinessReport:
    """Classify tests across ``runs``, given in chronological order.

    An empty ``runs`` sequence, or runs without cases, produce an empty report.
    """
    per_run: list[dict[str, str]] = []
    durations: dict[str, list[float]] = {}
    seen: set[str] = set()
    for run in runs:
        grouped: dict[str, list[TestCase]] = {}
        for case in run:
            grouped.setdefault(case.identifier, []).append(case)
        statuses: dict[str, str] = {}
        for identifier, instances in grouped.items():
            status = _run_status(instances)
            statuses[identifier] = status
            seen.add(identifier)
            if status in (PASSED, FAILED):
                durations.setdefault(identifier, []).extend(
                    case.duration for case in instances if case.duration is not None
                )
        per_run.append(statuses)

    tests: list[TestClassification] = []
    not_executed: list[str] = []
    for identifier in sorted(seen):
        history = tuple(run.get(identifier, ABSENT) for run in per_run)
        executed = [status for status in history if status in (PASSED, FAILED)]
        if not executed:
            not_executed.append(identifier)
            continue
        passed = executed.count(PASSED)
        transitions = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
        flakiness = transitions / (len(executed) - 1) if len(executed) > 1 else 0.0
        tests.append(
            TestClassification(
                identifier=identifier,
                classification=_classify(history),
                history=history,
                runs=len(per_run),
                executed_runs=len(executed),
                passed_runs=passed,
                failed_runs=len(executed) - passed,
                skipped_runs=history.count(SKIPPED),
                pass_rate=passed / len(executed),
                transitions=transitions,
                flakiness=flakiness,
                duration_p95=_p95(durations.get(identifier, [])),
            )
        )
    return FlakinessReport(
        run_count=len(per_run),
        tests=tuple(tests),
        not_executed=tuple(not_executed),
    )


def analyze_junit_documents(documents: Sequence[bytes | str]) -> FlakinessReport:
    """Parse each JUnit document (one per run, oldest first) and classify."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def _ranked(report: FlakinessReport) -> list[TestClassification]:
    """Most flaky first, then most failing runs, then identifier."""
    return sorted(
        report.tests,
        key=lambda t: (-t.flakiness, -t.failed_runs, t.identifier),
    )


def _report_dict(report: FlakinessReport) -> Mapping[str, object]:
    return {
        "run_count": report.run_count,
        "not_executed": list(report.not_executed),
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "history": list(t.history),
                "runs": t.runs,
                "executed_runs": t.executed_runs,
                "passed_runs": t.passed_runs,
                "failed_runs": t.failed_runs,
                "skipped_runs": t.skipped_runs,
                "pass_rate": t.pass_rate,
                "transitions": t.transitions,
                "flakiness": t.flakiness,
                "duration_p95": t.duration_p95,
            }
            for t in report.tests
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, tests sorted by identifier."""
    return json.dumps(_report_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(value: str) -> str:
    return " ".join(value.split()).replace("|", "\\|")


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table ranked by flakiness, then failing runs."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Executed | Failed"
        " | Flakiness | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if not report.tests:
        lines.append("| - | No executed tests | - | - | - | - | - | - | - |")
    for rank, t in enumerate(_ranked(report), start=1):
        p95 = "-" if t.duration_p95 is None else f"{t.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(t.identifier)} | {t.classification} "
            f"| {t.pass_rate:.4f} | {t.executed_runs} | {t.failed_runs} "
            f"| {t.flakiness:.4f} | {t.transitions} | {p95} |"
        )
    if report.not_executed:
        lines += ["", "Not executed in any run: "
                  + ", ".join(_md_cell(name) for name in report.not_executed)]
    return "\n".join(lines) + "\n"
