"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no internal or external entities are ever defined or
expanded.  Failure messages and captured output are ignored.

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are aggregated across runs and the test is classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passing runs followed only by failures,
  i.e. a single pass-to-fail transition that is still failing;
* ``flaky`` -- any other mix of passes and failures.

Tests that were skipped in every run they appear in are not classified and
are listed separately.  Pass rates are exact :class:`fractions.Fraction`
values and the duration p95 uses the nearest-rank method over executed runs.
"""

from __future__ import annotations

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

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SUITE_TAGS = frozenset({"testsuites", "testsuite"})
# Matched anywhere in the document, not only in the prolog: fail closed.
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# Worst outcome wins when a test appears more than once in a single run.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in one run."""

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
    flips: int
    pass_rate: Fraction
    duration_p95: float
    history: tuple[str, ...]

    @property
    def executed(self) -> int:
        """Number of runs in which the test ran (passed or failed)."""
        return self.passed + self.failed

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable mapping; ``pass_rate`` is ``"p/q"``."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "executed": self.executed,
            "flips": self.flips,
            "pass_rate": str(self.pass_rate),
            "duration_p95": self.duration_p95,
            "history": list(self.history),
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    """Parse a ``time`` attribute; missing means zero, invalid is an error."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time for test {identifier!r}")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    duration = _parse_duration(testcase.get("time"), identifier)
    return CaseResult(identifier=identifier, status=status, duration=duration)


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in report order.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and namespaces are ignored.  Empty or
    whitespace-only input, or a suite without test cases, yields ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root element, or carries an
            invalid ``time`` attribute.  Messages never echo document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DECLARATION_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _SUITE_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _collapse_run(cases: Iterable[CaseResult]) -> dict[str, CaseResult]:
    """Merge duplicate test cases in one run: worst status, longest duration."""
    merged: dict[str, CaseResult] = {}
    for case in cases:
        previous = merged.get(case.identifier)
        if previous is None:
            merged[case.identifier] = case
            continue
        status = max(previous.status, case.status, key=_SEVERITY.__getitem__)
        merged[case.identifier] = CaseResult(
            identifier=case.identifier,
            status=status,
            duration=max(previous.duration, case.duration),
        )
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify the ordered executed outcomes of one test."""
    if FAILED not in outcomes:
        return STABLE_PASS
    if PASSED not in outcomes:
        return STABLE_FAIL
    first_failure = outcomes.index(FAILED)
    if PASSED not in outcomes[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(test: TestFlakiness) -> tuple[int, int, str]:
    """Most flips first, then most failures, then identifier."""
    return (-test.flips, -test.failed, test.identifier)


def aggregate_runs(runs: Sequence[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs, given oldest first, into a ranked report."""
    collapsed = [_collapse_run(run) for run in runs]
    identifiers = sorted({ident for run in collapsed for ident in run})

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in identifiers:
        seen = [run[identifier] for run in collapsed if identifier in run]
        executed = [case for case in seen if case.status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        outcomes = [case.status for case in executed]
        passed = outcomes.count(PASSED)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(outcomes),
                passed=passed,
                failed=outcomes.count(FAILED),
                skipped=len(seen) - len(executed),
                flips=sum(a != b for a, b in zip(outcomes, outcomes[1:])),
                pass_rate=Fraction(passed, len(outcomes)),
                duration_p95=_p95([case.duration for case in executed]),
                history=tuple(case.status for case in seen),
            )
        )

    return FlakinessReport(
        run_count=len(collapsed),
        tests=tuple(sorted(tests, key=_rank_key)),
        skipped_only=tuple(skipped_only),
    )


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports, given oldest first, and aggregate them."""
    return aggregate_runs([parse_junit_run(text) for text in xml_texts])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "tests": [test.to_dict() for test in report.tests],
        "skipped_only": list(report.skipped_only),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as Markdown."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed/Executed "
        "| Failures | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {float(test.pass_rate) * 100:.2f}% | {test.passed}/{test.executed} "
            f"| {test.failed} | {test.flips} | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.skipped_only:
        lines += ["", "Skipped in every run:", ""]
        lines += [f"- {_md_cell(ident)}" for ident in report.skipped_only]
    return "\n".join(lines) + "\n"
