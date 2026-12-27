"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a JUnit XML document.  Runs are supplied in chronological
order; the outcomes of every test are then combined across those runs and
classified as one of:

``stable_pass``
    every executed run passed.
``stable_fail``
    every executed run failed.
``newly_regressed``
    the test passed in every executed run before a trailing streak of
    failures, and the most recent executed run failed.
``flaky``
    any other mix of passed and failed executed runs.

Skipped runs are not outcomes: they neither count as passes nor as failures.
A test that was only ever skipped has no executed run to classify and is
listed under ``never_executed`` instead.

XML is parsed with :mod:`xml.etree.ElementTree` through an
:class:`~xml.etree.ElementTree.XMLParser` whose target refuses ``<!DOCTYPE>``.
The parser itself makes that decision, so the check also applies to documents
whose encoding is detected by expat (for example UTF-16 with or without a byte
order mark) and to text input.  Entities can only be declared inside a
DOCTYPE, so refusing the DOCTYPE refuses every entity declaration.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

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


class UnsafeJUnitXMLError(ValueError):
    """Raised when a JUnit document declares a DOCTYPE (and so entities)."""


class _NoDoctypeTreeBuilder(ET.TreeBuilder):
    """Tree builder that makes the XML parser refuse any DOCTYPE."""

    def doctype(self, name, public_id, system_id):  # noqa: D102
        raise UnsafeJUnitXMLError(
            "JUnit XML with a DOCTYPE declaration is not supported"
        )


@dataclass(frozen=True)
class TestOutcome:
    """Combined outcome of one test identifier within one run."""

    __test__ = False  # not a pytest test class

    status: str
    durations: tuple[float, ...]


@dataclass(frozen=True)
class TestHistory:
    """Aggregated results of one test identifier across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str | None
    runs_seen: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    flakiness_score: float
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`.

    ``tests`` holds the classified tests, ranked by flakiness score (highest
    first), then failure count (highest first), then identifier.  ``rank`` is
    the 1-based position in that order.  ``never_executed`` holds the sorted
    identifiers of tests that were only ever skipped.
    """

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[tuple[int, TestHistory], ...]
    never_executed: tuple[str, ...]

    def counts(self) -> dict[str, int]:
        """Number of classified tests per classification."""
        result = {name: 0 for name in CLASSIFICATIONS}
        for _, history in self.tests:
            result[history.classification] += 1
        return result


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_document(document: str | bytes) -> ET.Element | None:
    """Parse one JUnit document, refusing DOCTYPE declarations.

    Returns ``None`` for an empty or whitespace-only document.
    """
    if isinstance(document, str):
        if not document.strip():
            return None
    elif isinstance(document, (bytes, bytearray)):
        if not bytes(document).strip():
            return None
    else:
        raise TypeError("JUnit document must be str or bytes")

    parser = ET.XMLParser(target=_NoDoctypeTreeBuilder())
    try:
        parser.feed(document)
        return parser.close()
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None


def _parse_duration(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        raise ValueError("invalid JUnit testcase time attribute") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid JUnit testcase time attribute")
    return seconds


def _case_outcome(testcase: ET.Element) -> tuple[str, str, float | None]:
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
    return identifier, status, _parse_duration(testcase.get("time"))


def parse_run(document: str | bytes) -> dict[str, TestOutcome]:
    """Return the combined outcome of each test identifier in one run.

    Every ``<testcase>`` in the document is read, whatever its nesting and
    whatever XML namespace it uses.  If one identifier appears several times,
    the run records it as failed when any instance failed, otherwise as passed
    when any instance passed, otherwise as skipped.  Durations are kept only
    for executed (non-skipped) instances.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        UnsafeJUnitXMLError: if the document declares a DOCTYPE.
        ValueError: if the document is malformed or a time attribute is
            not a finite non-negative number.  Messages never echo content.
    """
    root = _parse_document(document)
    if root is None:
        return {}

    gathered: dict[str, list[tuple[str, float | None]]] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        identifier, status, duration = _case_outcome(element)
        gathered.setdefault(identifier, []).append((status, duration))

    outcomes: dict[str, TestOutcome] = {}
    for identifier, instances in gathered.items():
        statuses = {status for status, _ in instances}
        if _FAILED in statuses:
            status = _FAILED
        elif _PASSED in statuses:
            status = _PASSED
        else:
            status = _SKIPPED
        durations = tuple(
            duration
            for instance_status, duration in instances
            if instance_status != _SKIPPED and duration is not None
        )
        outcomes[identifier] = TestOutcome(status=status, durations=durations)
    return outcomes


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile: the value at rank ceil(0.95 * n)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed statuses (passed/failed)."""
    if all(status == _PASSED for status in statuses):
        return STABLE_PASS
    if all(status == _FAILED for status in statuses):
        return STABLE_FAIL
    # Start of the trailing streak of failures.
    start = len(statuses)
    while start > 0 and statuses[start - 1] == _FAILED:
        start -= 1
    if statuses[-1] == _FAILED and start >= 1 and all(
        status == _PASSED for status in statuses[:start]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _history_for(
    identifier: str, observations: Sequence[TestOutcome]
) -> TestHistory:
    executed_outcomes = [o for o in observations if o.status != _SKIPPED]
    statuses = [o.status for o in executed_outcomes]
    passed = statuses.count(_PASSED)
    failed = statuses.count(_FAILED)
    executed = passed + failed
    skipped = len(observations) - executed

    if executed == 0:
        classification = None
        pass_rate = None
        flakiness = 0.0
        p95 = None
    else:
        classification = _classify(statuses)
        pass_rate = passed / executed
        transitions = sum(
            1 for before, after in zip(statuses, statuses[1:]) if before != after
        )
        flakiness = transitions / (executed - 1) if executed > 1 else 0.0
        p95 = _p95(
            [d for o in executed_outcomes for d in o.durations]
        )

    return TestHistory(
        identifier=identifier,
        classification=classification,
        runs_seen=len(observations),
        executed=executed,
        passed=passed,
        failed=failed,
        skipped=skipped,
        pass_rate=pass_rate,
        flakiness_score=flakiness,
        duration_p95=p95,
    )


def analyze_runs(documents: Iterable[str | bytes]) -> FlakinessReport:
    """Aggregate JUnit XML documents given in chronological CI order.

    An empty sequence of runs, or runs without test cases, produce a report
    with no classified tests.

    Raises the same exceptions as :func:`parse_run`; the first invalid
    document aborts the analysis.
    """
    per_run: list[dict[str, TestOutcome]] = [parse_run(doc) for doc in documents]

    observations: dict[str, list[TestOutcome]] = {}
    for run in per_run:
        for identifier, outcome in run.items():
            observations.setdefault(identifier, []).append(outcome)

    histories = [
        _history_for(identifier, observed)
        for identifier, observed in observations.items()
    ]
    classified = [h for h in histories if h.classification is not None]
    never = sorted(h.identifier for h in histories if h.classification is None)

    classified.sort(key=lambda h: (-h.flakiness_score, -h.failed, h.identifier))
    ranked = tuple((rank, h) for rank, h in enumerate(classified, start=1))
    return FlakinessReport(
        run_count=len(per_run),
        tests=ranked,
        never_executed=tuple(never),
    )


def _history_to_dict(rank: int, history: TestHistory) -> dict[str, object]:
    return {
        "rank": rank,
        "identifier": history.identifier,
        "classification": history.classification,
        "runs_seen": history.runs_seen,
        "executed": history.executed,
        "passed": history.passed,
        "failed": history.failed,
        "skipped": history.skipped,
        "pass_rate": history.pass_rate,
        "flakiness_score": history.flakiness_score,
        "duration_p95": history.duration_p95,
    }


def to_json(report: FlakinessReport) -> str:
    """Serialize a report as deterministic JSON (sorted keys, trailing newline)."""
    payload = {
        "run_count": report.run_count,
        "summary": report.counts(),
        "tests": [_history_to_dict(rank, h) for rank, h in report.tests],
        "never_executed": list(report.never_executed),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _fmt_rate(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def to_markdown(report: FlakinessReport) -> str:
    """Render a report as a Markdown triage document with a ranked table."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Classification | Tests |",
        "| --- | ---: |",
    ]
    for name, count in report.counts().items():
        lines.append(f"| {name} | {count} |")
    lines += ["", "## Ranked tests", ""]
    if not report.tests:
        lines.append("_No executed tests to classify._")
    else:
        lines += [
            "| Rank | Test | Classification | Executed | Passed | Failed "
            "| Pass rate | Flakiness | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, h in report.tests:
            p95 = "-" if h.duration_p95 is None else f"{h.duration_p95:.6g}"
            lines.append(
                f"| {rank} | {_md_cell(h.identifier)} | {h.classification} "
                f"| {h.executed} | {h.passed} | {h.failed} "
                f"| {_fmt_rate(h.pass_rate)} | {h.flakiness_score:.4f} | {p95} |"
            )
    if report.never_executed:
        lines += ["", "## Never executed (skipped in every run)", ""]
        lines += [f"- {_md_cell(name)}" for name in report.never_executed]
    return "\n".join(lines) + "\n"
