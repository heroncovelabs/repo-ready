"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``), given oldest first.  Every ``<testcase>`` is reduced to a
status (passed, failed or skipped) and an optional duration, then the
executed (non-skipped) outcomes of each test are aggregated across runs:

* ``stable_pass`` -- every executed outcome passed.
* ``stable_fail`` -- every executed outcome failed.
* ``newly_regressed`` -- the test passed, then failed in every later run
  (a single pass-to-fail transition that is still failing).
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped (or absent) in every run have no executed outcome
and are listed separately instead of being classified.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing, so no
entity is ever defined or expanded.  Failure messages and captured output are
never read, so secrets printed by tests cannot leak into the reports.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
# Within one run a test reported more than once keeps its worst outcome.
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float | None
    history: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping; ``pass_rate`` stays exact."""
        return {
            "classification": self.classification,
            "duration_p95": self.duration_p95,
            "failures": self.failures,
            "history": self.history,
            "identifier": self.identifier,
            "pass_rate": str(self.pass_rate),
            "passes": self.passes,
            "skips": self.skips,
            "transitions": self.transitions,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus the tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("JUnit testcase has a non-numeric time attribute") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("JUnit testcase time must be a finite, non-negative number")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML run into results keyed by test identifier.

    The identifier is ``classname.name`` (or just ``name``).  A case reported
    more than once keeps its worst status and its longest duration.  Empty
    input and empty suites yield an empty mapping.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has an invalid ``time`` attribute.  The
            message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return {}
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in {"testsuites", "testsuite"}:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        case = _case_result(element)
        previous = results.get(case.identifier)
        if previous is not None:
            status = max(previous.status, case.status, key=_STATUS_SEVERITY.__getitem__)
            durations = [d for d in (previous.duration, case.duration) if d is not None]
            case = CaseResult(case.identifier, status, max(durations, default=None))
        results[case.identifier] = case
    return results


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, an actually observed value."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, outcomes: Sequence[CaseResult | None]) -> TestFlakiness:
    statuses = [outcome.status if outcome else None for outcome in outcomes]
    executed = [
        outcome for outcome in outcomes if outcome and outcome.status != SKIPPED
    ]
    executed_statuses = [outcome.status for outcome in executed]
    passes = executed_statuses.count(PASSED)
    failures = executed_statuses.count(FAILED)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed_statuses),
        passes=passes,
        failures=failures,
        skips=statuses.count(SKIPPED),
        transitions=sum(
            before != after
            for before, after in zip(executed_statuses, executed_statuses[1:])
        ),
        pass_rate=Fraction(passes, passes + failures),
        duration_p95=_p95(
            [outcome.duration for outcome in executed if outcome.duration is not None]
        ),
        history="".join(_HISTORY_SYMBOLS[status] for status in statuses),
    )


def _rank_key(test: TestFlakiness) -> tuple[int, int, Fraction, str]:
    return (-test.transitions, -test.failures, test.pass_rate, test.identifier)


def analyze_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML documents of CI runs given oldest first.

    Tests are ranked by transitions between passing and failing (most flaky
    first), then failure count, then lowest pass rate, then identifier.
    """
    parsed = [parse_junit_run(run) for run in runs]
    identifiers = sorted({identifier for run in parsed for identifier in run})

    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier in identifiers:
        outcomes = [run.get(identifier) for run in parsed]
        if all(outcome is None or outcome.status == SKIPPED for outcome in outcomes):
            never_executed.append(identifier)
        else:
            tests.append(_aggregate(identifier, outcomes))
    return FlakinessReport(
        run_count=len(parsed),
        tests=tuple(sorted(tests, key=_rank_key)),
        never_executed=tuple(never_executed),
    )


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys."""
    payload = {
        "never_executed": list(report.never_executed),
        "run_count": report.run_count,
        "tests": [test.to_dict() for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {float(test.pass_rate):.2%} ({test.pass_rate}) | {test.failures} "
            f"| {test.transitions} | {p95} | `{test.history}` |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | | | | | | |")
    if report.never_executed:
        lines += ["", "Never executed (skipped or absent in every run):", ""]
        lines += [f"- {_md_cell(identifier)}" for identifier in report.never_executed]
    return "\n".join(lines) + "\n"
