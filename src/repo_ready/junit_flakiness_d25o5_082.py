"""Classify tests as stable, flaky or newly regressed across ordered CI runs.

``parse_junit_xml`` reads one JUnit XML report, ``analyze_runs`` aggregates
several reports ordered oldest to newest, and ``render_json`` and
``render_markdown`` emit the result deterministically.

Classification looks at executed outcomes only; skipped and absent results are
ignored:

* ``stable_pass``: every execution passed;
* ``stable_fail``: every execution failed;
* ``newly_regressed``: one or more passing runs followed only by failing runs;
* ``flaky``: any other mixture, including a test that recovered after failing
  and a test that both passed and failed within a single run.

Tests that never executed cannot be classified and are listed separately.

``pass_rate`` is the exact fraction of executions that passed.  ``flakiness``
is the exact fraction of consecutive executions whose outcome changed, and is
zero for tests that are not flaky.  ``duration_p95_s`` is the nearest-rank 95th
percentile of the executed durations, so it is always an observed value.

Failure messages and captured output are dropped, so secrets printed by tests
do not reach the reports or error messages.
"""

from __future__ import annotations

import html
import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
# Additional per-run states used in ``TestFlakiness.history``.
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
_DECLARATION_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_GROUPED_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]|~])")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>``; ``duration_s`` is ``None`` when not reported."""

    identifier: str
    status: str
    duration_s: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated results of one test that executed at least once.

    ``passed``, ``failed`` and ``skipped`` count test cases, while ``history``
    holds one state per run, oldest first.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95_s: float | None
    history: tuple[str, ...]


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked tests, plus sorted identifiers of tests that were only skipped."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]


def _has_forbidden_declaration(text: str) -> bool:
    """Whether the prolog holds a DOCTYPE or ENTITY declaration.

    These are only legal before the root element, so the scan skips comments
    and processing instructions and stops at the first other markup.  The same
    text inside CDATA or comments is harmless and is not reported.
    """
    position = 0
    while True:
        while position < len(text) and text[position].isspace():
            position += 1
        if text.startswith("<?", position):
            terminator, start = "?>", position + 2
        elif text.startswith("<!--", position):
            terminator, start = "-->", position + 4
        else:
            return _DECLARATION_RE.match(text, position) is not None
        end = text.find(terminator, start)
        if end < 0:
            return False  # unterminated: the XML parser rejects it
        position = end + len(terminator)


def _local_name(tag: str) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute, accepting ``1,234.5`` style grouping."""
    text = (raw or "").strip()
    if not text:
        return None
    if _GROUPED_NUMBER_RE.fullmatch(text):
        text = text.replace(",", "")
    try:
        seconds = float(text)
    except ValueError:
        seconds = math.nan
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("testcase time must be a finite non-negative number")
    return seconds


def _case_result(testcase: ET.Element) -> CaseResult:
    """Convert one ``<testcase>`` element; a failure wins over a skip."""
    name = (testcase.get("name") or "").strip()
    if not name:
        raise ValueError("testcase without a name")
    classname = (testcase.get("classname") or "").strip()
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(
        identifier=f"{classname}.{name}" if classname else name,
        status=status,
        duration_s=_parse_duration(testcase.get("time")),
    )


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test cases, in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; suites may be nested
    or empty and XML namespaces are ignored.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document has a DOCTYPE or ENTITY declaration, is
            not well-formed, or is not a valid JUnit report.  The message
            never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    # Strip every BOM: the XML parser skips one itself, so a leftover BOM would
    # hide a DOCTYPE from the scan below.
    text = xml_text.lstrip(_BOM)
    if _has_forbidden_declaration(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    except UnicodeEncodeError:
        raise ValueError("JUnit XML contains invalid characters") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be testsuites or testsuite")
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_state(cases: Sequence[CaseResult]) -> str:
    """Collapse every result of one test within one run into a single state."""
    statuses = {case.status for case in cases}
    if {PASSED, FAILED} <= statuses:
        return MIXED
    for status in (FAILED, PASSED, SKIPPED):
        if status in statuses:
            return status
    return ABSENT


def _classify(history: Iterable[str]) -> str:
    """Classify per-run states, at least one of which must be executed."""
    executed = [state for state in history if state not in (SKIPPED, ABSENT)]
    states = set(executed)
    if states == {PASSED}:
        return STABLE_PASS
    if states == {FAILED}:
        return STABLE_FAIL
    if MIXED not in states and FAILED not in executed[: executed.count(PASSED)]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Iterable[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` without samples."""
    ordered = sorted(durations)
    if not ordered:
        return None
    rank = (95 * len(ordered) + 99) // 100  # integer ceil(0.95 * n)
    return ordered[rank - 1]


def _aggregate(identifier: str, runs: Sequence[Sequence[CaseResult]]) -> TestFlakiness:
    """Aggregate one test, given its results in every run."""
    cases = [case for run in runs for case in run]
    executed = [case for case in cases if case.status != SKIPPED]
    outcomes = [case.status for case in executed]
    history = tuple(_run_state(run) for run in runs)
    classification = _classify(history)
    flakiness = Fraction(0)
    if classification == FLAKY:
        changes = sum(a != b for a, b in zip(outcomes, outcomes[1:]))
        flakiness = Fraction(changes, len(outcomes) - 1)
    passed = outcomes.count(PASSED)
    return TestFlakiness(
        identifier=identifier,
        classification=classification,
        passed=passed,
        failed=len(outcomes) - passed,
        skipped=len(cases) - len(executed),
        pass_rate=Fraction(passed, len(outcomes)),
        flakiness=flakiness,
        duration_p95_s=_p95(
            case.duration_s for case in executed if case.duration_s is not None
        ),
        history=history,
    )


def analyze_runs(xml_reports: Iterable[str]) -> FlakinessReport:
    """Aggregate JUnit XML reports, one per CI run, ordered oldest to newest.

    Tests are ranked by descending flakiness, then descending failure count,
    then identifier.

    Raises:
        TypeError: if ``xml_reports`` is a single string or holds non-strings.
        ValueError: if any report is rejected by :func:`parse_junit_xml`; the
            message names the 1-based run.
    """
    if isinstance(xml_reports, (str, bytes)):
        raise TypeError("xml_reports must be an iterable of XML strings")
    runs: list[dict[str, list[CaseResult]]] = []
    for number, xml_text in enumerate(xml_reports, start=1):
        try:
            cases = parse_junit_xml(xml_text)
        except ValueError as exc:
            raise ValueError(f"run {number}: {exc}") from None
        grouped: dict[str, list[CaseResult]] = {}
        for case in cases:
            grouped.setdefault(case.identifier, []).append(case)
        runs.append(grouped)

    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier in sorted({identifier for run in runs for identifier in run}):
        results = [run.get(identifier, []) for run in runs]
        if all(case.status == SKIPPED for run in results for case in run):
            never_executed.append(identifier)
        else:
            tests.append(_aggregate(identifier, results))
    tests.sort(key=lambda test: (-test.flakiness, -test.failed, test.identifier))
    return FlakinessReport(len(runs), tuple(tests), tuple(never_executed))


def _summary(report: FlakinessReport) -> dict[str, int]:
    """Count tests per classification, including zero counts."""
    found = [test.classification for test in report.tests]
    return {name: found.count(name) for name in CLASSIFICATIONS}


def render_json(report: FlakinessReport) -> str:
    """Render sorted-key JSON, with tests in ranked order.

    Rates are given both as floats and as exact ``numerator/denominator``
    strings in the ``*_exact`` keys.
    """
    payload = {
        "run_count": report.run_count,
        "summary": _summary(report),
        "never_executed": list(report.never_executed),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": float(test.pass_rate),
                "pass_rate_exact": _ratio(test.pass_rate),
                "flakiness": float(test.flakiness),
                "flakiness_exact": _ratio(test.flakiness),
                "duration_p95_s": test.duration_p95_s,
                "history": list(test.history),
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _ratio(value: Fraction) -> str:
    """Format a fraction as ``n/d``, keeping the denominator when it is 1."""
    return f"{value.numerator}/{value.denominator}"


def _markdown_text(text: str) -> str:
    """Escape untrusted text for use in a one-line Markdown table cell."""
    collapsed = html.escape(" ".join(text.split()), quote=False)
    return _MARKDOWN_SPECIAL_RE.sub(r"\\\1", collapsed)


def render_markdown(report: FlakinessReport) -> str:
    """Render a summary table and a triage table in ranked order."""
    lines = [
        "# Test flakiness report",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Classification | Tests |",
        "| --- | ---: |",
    ]
    lines += [f"| {name} | {count} |" for name, count in _summary(report).items()]
    lines += ["", "## Triage", ""]
    if report.tests:
        lines += [
            "| Rank | Test | Classification | Flakiness | Failures | Pass rate | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    else:
        lines.append("No executed tests.")
    for rank, test in enumerate(report.tests, start=1):
        p95 = "n/a" if test.duration_p95_s is None else f"{test.duration_p95_s:.3f}"
        cells = (
            str(rank),
            _markdown_text(test.identifier),
            test.classification,
            f"{_ratio(test.flakiness)} ({float(test.flakiness):.2%})",
            str(test.failed),
            f"{_ratio(test.pass_rate)} ({float(test.pass_rate):.2%})",
            p95,
        )
        lines.append(f"| {' | '.join(cells)} |")
    if report.never_executed:
        lines += ["", "## Never executed", ""]
        lines += [f"- {_markdown_text(name)}" for name in report.never_executed]
    return "\n".join(lines) + "\n"
