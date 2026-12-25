"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed: such text inside CDATA is rejected too), so no
entity is ever defined or expanded.

Runs are given oldest first.  For every test, the outcomes of the runs in
which it executed (passed or failed; skipped runs carry no signal) decide its
classification:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition ending in the latest executed run;
* ``flaky`` -- any other mix of passes and failures.

Tests that never executed (skipped or absent in every run) are listed
separately instead of being classified.

Pass rates and flakiness scores are exact :class:`fractions.Fraction` values.
The flakiness score is the number of outcome changes between consecutive
executed runs divided by the number of such run pairs.  The duration p95 uses
the nearest-rank method over executed runs, so it is always an observed value.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_STATUS_SEVERITY = {PASSED: 0, SKIPPED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", ABSENT: "-"}
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float
    history: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view; fractions become ``"n/d"``."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": _fraction_text(self.pass_rate),
            "flakiness": _fraction_text(self.flakiness),
            "duration_p95": self.duration_p95,
            "history": list(self.history),
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus the tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    unexecuted: tuple[str, ...]


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not 0.0 <= duration < float("inf"):  # also rejects NaN
        raise ValueError("invalid testcase time attribute")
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
    """Parse one run's JUnit XML report into results keyed by test identifier.

    The identifier is ``classname.name``.  A case with a ``<failure>`` or
    ``<error>`` child failed, one with ``<skipped>`` was skipped, any other
    passed.  When an identifier repeats within a run (for example reruns),
    the most severe status wins (failed > skipped > passed) and durations add.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed, has a root other than ``<testsuites>``/``<testsuite>``
            or carries an invalid ``time``.  Messages never echo content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        case = _case_result(element)
        previous = results.get(case.identifier)
        if previous is not None:
            status = max(previous.status, case.status, key=_STATUS_SEVERITY.__getitem__)
            case = CaseResult(case.identifier, status, previous.duration + case.duration)
        results[case.identifier] = case
    return results


def _p95(durations: Sequence[float]) -> float:
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n), nearest-rank
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, cases: Sequence[CaseResult | None]) -> TestFlakiness:
    history = tuple(case.status if case else ABSENT for case in cases)
    executed = [case for case in cases if case and case.status != SKIPPED]
    statuses = [case.status for case in executed]
    passed = statuses.count(PASSED)
    changes = sum(1 for before, after in zip(statuses, statuses[1:]) if before != after)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(statuses),
        passed=passed,
        failed=statuses.count(FAILED),
        skipped=history.count(SKIPPED),
        pass_rate=Fraction(passed, len(statuses)),
        flakiness=Fraction(changes, len(statuses) - 1) if len(statuses) > 1 else Fraction(0),
        duration_p95=_p95([case.duration for case in executed]),
        history=history,
    )


def classify_runs(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked :class:`FlakinessReport`.

    Tests are ranked by flakiness score, then failure count (both descending),
    then identifier, so the output is deterministic.
    """
    identifiers = sorted({identifier for run in runs for identifier in run})
    tests: list[TestFlakiness] = []
    unexecuted: list[str] = []
    for identifier in identifiers:
        cases = [run.get(identifier) for run in runs]
        if all(case is None or case.status == SKIPPED for case in cases):
            unexecuted.append(identifier)
        else:
            tests.append(_aggregate(identifier, cases))
    tests.sort(key=lambda test: (-test.flakiness, -test.failed, test.identifier))
    return FlakinessReport(len(runs), tuple(tests), tuple(unexecuted))


def analyze_junit_runs(xml_reports: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports of ordered runs (oldest first) and classify them."""
    return classify_runs([parse_junit_run(text) for text in xml_reports])


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON with sorted keys."""
    payload = {
        "run_count": report.run_count,
        "tests": [test.to_dict() for test in report.tests],
        "unexecuted": list(report.unexecuted),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Flakiness | Failures | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        history = " ".join(_HISTORY_SYMBOLS[status] for status in test.history)
        lines.append(
            f"| {rank} | {_markdown_cell(test.identifier)} | {test.classification} "
            f"| {_fraction_text(test.pass_rate)} ({float(test.pass_rate):.1%}) "
            f"| {_fraction_text(test.flakiness)} | {test.failed} "
            f"| {test.duration_p95:.3f} | {history} |"
        )
    if report.unexecuted:
        lines += ["", "Never executed: " + ", ".join(_markdown_cell(i) for i in report.unexecuted)]
    return "\n".join(lines) + "\n"
