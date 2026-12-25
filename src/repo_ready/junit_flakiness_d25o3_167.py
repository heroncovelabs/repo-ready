"""Classify tests as stable, flaky or newly regressed from several JUnit runs.

``analyze_junit_runs`` takes JUnit XML reports ordered from the oldest CI run
to the newest and assigns every executed test one classification:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: one or more passes followed only by failures, with the
  change happening between two runs;
- ``flaky``: any other mix of passes and failures, including a test that both
  passed and failed within one run, or that failed and later recovered.

Skipped executions and runs without the test are not evidence either way: they
affect neither the classification, the pass rate nor the durations.  Tests that
never executed are listed separately as ``not_executed``.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any document type declaration
aborts parsing before the entities it contains are declared, whatever the
document encoding.  Failure messages and captured output are dropped, so secrets
printed by tests do not reach the reports or error messages.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
MIXED = "mixed"
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_THOUSANDS_RE = re.compile(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?")
_P95 = Fraction(95, 100)


class UnsafeXmlError(ValueError):
    """Raised when a report carries a DOCTYPE, and so possibly entities."""


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>``: its identifier, status and duration if reported.

    ``status`` is :data:`PASSED`, :data:`FAILED` or :data:`SKIPPED`.
    """

    identifier: str
    status: str
    duration_s: float | None = None


@dataclass(frozen=True)
class FlakinessRecord:
    """Aggregated outcome of one test over all runs.

    ``pass_rate`` is exactly ``passed / (passed + failed)``.  ``flakiness`` is
    the share of consecutive executions whose outcome changed for flaky tests
    and zero for every other classification.  ``duration_p95_s`` is the linearly
    interpolated 95th percentile, or ``None`` when no duration was reported.
    ``history`` has one status per run, oldest first; it may contain
    :data:`MIXED` (passed and failed in one run) and :data:`ABSENT`.
    """

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95_s: float | None
    history: tuple[str, ...]


@dataclass(frozen=True)
class FlakinessReport:
    """Triage result: ``tests`` are ranked, ``not_executed`` is sorted."""

    run_count: int
    tests: tuple[FlakinessRecord, ...]
    not_executed: tuple[str, ...]


class _SafeTreeBuilder(ET.TreeBuilder):
    """Tree builder that aborts as soon as a DOCTYPE is opened."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise UnsafeXmlError("JUnit XML with DOCTYPE/ENTITY declarations is rejected")


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(value: str | None) -> float | None:
    """Parse a ``time`` attribute; unusable values count as not reported."""
    text = (value or "").strip()
    if _THOUSANDS_RE.fullmatch(text):
        text = text.replace(",", "")
    try:
        duration = float(text)
    except ValueError:
        return None
    return duration if math.isfinite(duration) and duration >= 0 else None


def _case_result(testcase: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(
        identifier=".".join(part for part in (classname, name) if part) or "<unnamed>",
        status=status,
        duration_s=_parse_duration(testcase.get("time")),
    )


def parse_junit_run(xml: str | bytes) -> tuple[CaseResult, ...]:
    """Parse the JUnit XML report of one run into results in document order.

    Test cases are found at any suite nesting level and XML namespaces are
    ignored.  Blank input and suites without test cases yield an empty tuple.

    Raises:
        TypeError: if ``xml`` is neither ``str`` nor ``bytes``.
        UnsafeXmlError: if the document has a DOCTYPE declaration.
        ValueError: if the document is not well-formed or its root is not
            ``<testsuites>`` or ``<testsuite>``.  Messages never include
            document content.
    """
    if not isinstance(xml, (str, bytes)):
        raise TypeError("xml must be str or bytes")
    if isinstance(xml, str):
        xml = xml.lstrip(_BOM)
    if not xml.strip():
        return ()
    try:
        root = ET.fromstring(xml, parser=ET.XMLParser(target=_SafeTreeBuilder()))
    except UnsafeXmlError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    except (ValueError, LookupError):
        raise ValueError("JUnit XML has an unsupported encoding") from None

    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _duration_p95(durations: Iterable[float]) -> float | None:
    """Linearly interpolated 95th percentile, computed without rounding error."""
    values = sorted(Fraction(repr(duration)) for duration in durations)
    if not values:
        return None
    position = _P95 * (len(values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return float(values[lower] + (values[upper] - values[lower]) * (position - lower))


def _run_status(cases: list[CaseResult]) -> str:
    """Collapse the results of one test within one run."""
    statuses = {case.status for case in cases}
    if {PASSED, FAILED} <= statuses:
        return MIXED
    for status in (FAILED, PASSED, SKIPPED):
        if status in statuses:
            return status
    return ABSENT


def _build_record(
    identifier: str, runs: list[list[CaseResult]]
) -> FlakinessRecord | None:
    """Aggregate one test, or return ``None`` if it never executed."""
    cases = [case for run in runs for case in run]
    executed = [case for case in cases if case.status != SKIPPED]
    if not executed:
        return None

    outcomes = [case.status for case in executed]
    passed = outcomes.count(PASSED)
    failed = len(outcomes) - passed
    transitions = sum(a != b for a, b in zip(outcomes, outcomes[1:]))
    history = tuple(_run_status(run) for run in runs)

    if not failed:
        classification = STABLE_PASS
    elif not passed:
        classification = STABLE_FAIL
    elif transitions == 1 and outcomes[-1] == FAILED and MIXED not in history:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return FlakinessRecord(
        identifier=identifier,
        classification=classification,
        passed=passed,
        failed=failed,
        skipped=len(cases) - len(executed),
        transitions=transitions,
        pass_rate=Fraction(passed, len(outcomes)),
        flakiness=(
            Fraction(transitions, len(outcomes) - 1)
            if classification == FLAKY
            else Fraction(0)
        ),
        duration_p95_s=_duration_p95(
            case.duration_s for case in executed if case.duration_s is not None
        ),
        history=history,
    )


def classify_runs(runs: Iterable[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, ordered oldest first, into a ranked report.

    A test reported several times in one run (such as a retry) contributes one
    execution per result.  Tests are ranked by descending flakiness, then
    descending failure count, then identifier.
    """
    grouped: list[dict[str, list[CaseResult]]] = []
    for run in runs:
        by_test: dict[str, list[CaseResult]] = {}
        for case in run:
            by_test.setdefault(case.identifier, []).append(case)
        grouped.append(by_test)

    records: list[FlakinessRecord] = []
    not_executed: list[str] = []
    for identifier in sorted({name for by_test in grouped for name in by_test}):
        record = _build_record(
            identifier, [by_test.get(identifier, []) for by_test in grouped]
        )
        if record is None:
            not_executed.append(identifier)
        else:
            records.append(record)
    records.sort(key=lambda item: (-item.flakiness, -item.failed, item.identifier))
    return FlakinessReport(len(grouped), tuple(records), tuple(not_executed))


def analyze_junit_runs(reports: Iterable[str | bytes]) -> FlakinessReport:
    """Parse and classify JUnit XML reports ordered from oldest to newest run.

    A single rejected report fails the whole analysis; the error is raised as
    by :func:`parse_junit_run`, prefixed with the 1-based run number.
    """
    if isinstance(reports, (str, bytes)):
        raise TypeError("reports must be an iterable of XML documents, not one document")
    runs = []
    for number, xml in enumerate(reports, start=1):
        try:
            runs.append(parse_junit_run(xml))
        except ValueError as exc:
            raise type(exc)(f"run {number}: {exc}") from None
    return classify_runs(runs)


def _summary(report: FlakinessReport) -> dict[str, int]:
    """Count tests per classification, in triage order."""
    found = [record.classification for record in report.tests]
    return {name: found.count(name) for name in CLASSIFICATIONS}


def render_json(report: FlakinessReport) -> str:
    """Render the report as JSON with sorted keys and ranked tests.

    Ratios appear both as unrounded numbers and as exact ``"n/d"`` fractions.
    """
    payload = {
        "run_count": report.run_count,
        "summary": _summary(report),
        "tests": [
            {
                "rank": rank,
                "identifier": record.identifier,
                "classification": record.classification,
                "passed": record.passed,
                "failed": record.failed,
                "skipped": record.skipped,
                "transitions": record.transitions,
                "pass_rate": float(record.pass_rate),
                "pass_rate_exact": _exact(record.pass_rate),
                "flakiness": float(record.flakiness),
                "flakiness_exact": _exact(record.flakiness),
                "duration_p95_s": record.duration_p95_s,
                "history": list(record.history),
            }
            for rank, record in enumerate(report.tests, start=1)
        ],
        "not_executed": list(report.not_executed),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _exact(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _code(text: str) -> str:
    """Format untrusted text as a code span that is safe in a table cell."""
    text = " ".join(text.split()).replace("|", "\\|")
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    padding = " " if longest else ""
    return f"{fence}{padding}{text}{padding}{fence}"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as Markdown with a summary and a ranked triage table."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Classification | Tests |",
        "| --- | ---: |",
    ]
    lines += [f"| {name} | {count} |" for name, count in _summary(report).items()]
    lines += ["", "## Ranked tests", ""]
    if report.tests:
        lines += [
            "| Rank | Test | Classification | Flakiness | Failures | Pass rate "
            "| Skipped | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, record in enumerate(report.tests, start=1):
            p95 = record.duration_p95_s
            cells = (
                str(rank),
                _code(record.identifier),
                record.classification,
                _exact(record.flakiness),
                str(record.failed),
                _exact(record.pass_rate),
                str(record.skipped),
                "n/a" if p95 is None else str(p95),
            )
            lines.append(f"| {' | '.join(cells)} |")
    else:
        lines.append("No executed tests.")
    if report.not_executed:
        lines += ["", "## Not executed", ""]
        lines += [f"- {_code(identifier)}" for identifier in report.not_executed]
    return "\n".join(lines) + "\n"
