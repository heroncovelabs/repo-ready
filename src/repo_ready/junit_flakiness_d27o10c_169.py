"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

:func:`parse_junit_run` turns one JUnit XML report into per-test outcomes.
:func:`analyze_runs` aggregates an ordered list of such reports (oldest first)
and classifies every executed test as one of:

``stable_pass``
    executed at least once and passed in every executed run.
``stable_fail``
    executed at least once and failed in every executed run.
``newly_regressed``
    passed in the earlier executed runs and failed in every run since, with a
    single pass-to-fail transition (``P+ F+``).
``flaky``
    any other history containing both passes and failures.

Skipped runs are excluded from the pass rate, duration and classification.
Tests that were only ever skipped are listed under ``unclassified``.

XML is parsed with :mod:`xml.etree.ElementTree`.  A ``<!DOCTYPE>`` is refused
by the parser itself: the :class:`ET.XMLParser` target raises as soon as the
parser reports a document type declaration.  This covers every encoding the
parser can detect on its own (including UTF-16 without a byte order mark), and
it runs before any entity can be declared, so no entity is defined or expanded.

Output is deterministic: :func:`to_json` uses sorted keys and
:func:`to_markdown` ranks rows by flip rate, failed runs and identifier.
"""

from __future__ import annotations

import json
import math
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_RATE_DIGITS = 4


class JUnitParseError(ValueError):
    """Raised for malformed XML or for a DOCTYPE declaration.

    Messages never include document content.
    """


class _NoDoctypeTarget(ET.TreeBuilder):
    """Parser target that refuses the DOCTYPE, the only place entities can be declared."""

    def doctype(self, name, pubid, system):  # noqa: D401 - parser callback
        raise JUnitParseError("JUnit XML with a DOCTYPE declaration is not supported")


@dataclass(frozen=True)
class CaseOutcome:
    """Outcome of one test in one run.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` when absent.
    """

    identifier: str
    status: str
    duration: float | None = None


@dataclass(frozen=True)
class TestRecord:
    """Aggregated history of one test across ordered runs."""

    identifier: str
    classification: str
    executed_runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flip_rate: float
    duration_p95: float | None


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every executed test plus the names of never-executed ones."""

    run_count: int
    tests: tuple[TestRecord, ...]
    unclassified: tuple[str, ...] = field(default=())


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _case_outcome(testcase: ET.Element) -> CaseOutcome:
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
    return CaseOutcome(
        identifier=identifier,
        status=status,
        duration=_parse_duration(testcase.get("time")),
    )


def parse_junit_run(report: str | bytes) -> dict[str, CaseOutcome]:
    """Parse one JUnit XML report into a per-identifier outcome map.

    Every ``<testcase>`` at any nesting depth is counted; namespaces are
    ignored.  If an identifier occurs several times in one run, it failed when
    any occurrence failed, was skipped when every occurrence was skipped, and
    passed otherwise.  Its duration is the largest ``time`` seen.

    Empty or whitespace-only input, or a document without test cases, yields
    an empty mapping.

    Raises:
        TypeError: if ``report`` is neither ``str`` nor ``bytes``.
        JUnitParseError: if the document has a DOCTYPE or is not well-formed.
    """
    if not isinstance(report, (str, bytes)):
        raise TypeError("report must be str or bytes")
    if not report.strip():
        return {}

    parser = ET.XMLParser(target=_NoDoctypeTarget())
    try:
        parser.feed(report)
        root = parser.close()
    except JUnitParseError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise JUnitParseError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    outcomes: dict[str, CaseOutcome] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        case = _case_outcome(element)
        previous = outcomes.get(case.identifier)
        if previous is None:
            outcomes[case.identifier] = case
            continue
        if FAILED in (previous.status, case.status):
            status = FAILED
        elif PASSED in (previous.status, case.status):
            status = PASSED
        else:
            status = SKIPPED
        durations = [d for d in (previous.duration, case.duration) if d is not None]
        duration = max(durations) if durations else None
        outcomes[case.identifier] = CaseOutcome(case.identifier, status, duration)
    return outcomes


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile: the smallest value covering 95% of samples."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify an executed history (``passed``/``failed`` only, oldest first)."""
    if all(s == PASSED for s in statuses):
        return STABLE_PASS
    if all(s == FAILED for s in statuses):
        return STABLE_FAIL
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    if transitions == 1 and statuses[0] == PASSED:
        return NEWLY_REGRESSED
    return FLAKY


def _record(identifier: str, history: Sequence[CaseOutcome]) -> TestRecord | None:
    statuses = [case.status for case in history]
    executed = [s for s in statuses if s != SKIPPED]
    if not executed:
        return None
    passed = executed.count(PASSED)
    failed = executed.count(FAILED)
    transitions = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    flip_rate = transitions / (len(executed) - 1) if len(executed) > 1 else 0.0
    durations = [
        case.duration
        for case in history
        if case.status != SKIPPED and case.duration is not None
    ]
    return TestRecord(
        identifier=identifier,
        classification=_classify(executed),
        executed_runs=len(executed),
        passed=passed,
        failed=failed,
        skipped=statuses.count(SKIPPED),
        pass_rate=round(passed / len(executed), _RATE_DIGITS),
        flip_rate=round(flip_rate, _RATE_DIGITS),
        duration_p95=_p95(durations),
    )


def analyze_runs(reports: Iterable[str | bytes]) -> FlakinessReport:
    """Aggregate ordered JUnit XML runs (oldest first) and classify each test.

    An empty iterable yields a report with ``run_count == 0`` and no tests.
    Tests missing from a run count as not run there, so they neither pass
    nor fail in it.  Tests are sorted by flip rate (descending), failed runs
    (descending), then identifier.

    Raises:
        JUnitParseError: if any report is malformed or has a DOCTYPE.
    """
    runs = [parse_junit_run(report) for report in reports]
    identifiers: set[str] = set()
    for run in runs:
        identifiers.update(run)

    records: list[TestRecord] = []
    unclassified: list[str] = []
    for identifier in sorted(identifiers):
        history = [run[identifier] for run in runs if identifier in run]
        record = _record(identifier, history)
        if record is None:
            unclassified.append(identifier)
        else:
            records.append(record)

    records.sort(key=lambda r: (-r.flip_rate, -r.failed, r.identifier))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(records),
        unclassified=tuple(unclassified),
    )


def to_json(report: FlakinessReport) -> str:
    """Serialize a report to deterministic JSON (sorted keys, fixed layout)."""
    payload = {
        "run_count": report.run_count,
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "executed_runs": t.executed_runs,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": t.pass_rate,
                "flip_rate": t.flip_rate,
                "duration_p95": t.duration_p95,
            }
            for t in report.tests
        ],
        "unclassified": list(report.unclassified),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _format_seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flip rate, then failed runs, then identifier."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Executed | Passed | Failed | Skipped "
        "| Pass rate | Flip rate | Duration p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_cell(t.identifier)} | {t.classification} "
            f"| {t.executed_runs} | {t.passed} | {t.failed} | {t.skipped} "
            f"| {t.pass_rate:.4f} | {t.flip_rate:.4f} "
            f"| {_format_seconds(t.duration_p95)} |"
        )
    if report.unclassified:
        lines += ["", "Never executed (skipped in every run):", ""]
        lines += [f"- {_cell(name)}" for name in report.unclassified]
    return "\n".join(lines) + "\n"
