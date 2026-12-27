"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML document into per-case results using
:mod:`xml.etree.ElementTree`.  Any ``<!DOCTYPE`` or ``<!ENTITY`` declaration
rejects the whole document before parsing (fail-closed), so no entity is ever
defined or expanded.

``classify_runs`` aggregates the results of runs given oldest first.  Skipped
outcomes are not executions: they count towards ``skips`` only.  Over the
executed outcomes of a test, in run order:

- ``stable_pass``: every execution passed;
- ``stable_fail``: every execution failed;
- ``newly_regressed``: it passed, then failed in every later execution
  (exactly one pass-to-fail transition, ending in failure);
- ``flaky``: any other mix of passes and failures.

Tests skipped in every run have no executed outcome and are listed separately
as ``unexecuted``.  Pass rates and flakiness scores are exact fractions; the
duration p95 uses the nearest-rank method over executed durations.

``render_json`` and ``render_markdown`` emit byte-for-byte deterministic
triage reports ranked by flakiness score, then failure count.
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
_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome; ``duration`` is ``None`` when unknown."""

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
    duration_p95: float | None

    @property
    def executions(self) -> int:
        """Number of outcomes that actually ran (passed or failed)."""
        return self.passes + self.failures

    @property
    def pass_rate(self) -> Fraction:
        """Exact share of executions that passed."""
        return Fraction(self.passes, self.executions)

    @property
    def flakiness_score(self) -> Fraction:
        """Share of consecutive execution pairs whose outcome flipped."""
        if self.executions < 2:
            return Fraction(0)
        return Fraction(self.transitions, self.executions - 1)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test plus never-run tests."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    unexecuted: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute, ignoring missing or invalid values."""
    if raw is None:
        return None
    try:
        value = float(raw.strip())
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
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
    return CaseResult(identifier, status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; suites without
    test cases yield an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has another root element.  The message
            never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text.lstrip(_BOM))
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` without durations."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) in integer math
    return ordered[rank - 1]


def _classify(executed: Sequence[str], transitions: int) -> str:
    """Pick a classification from executed outcomes in run order."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    if transitions == 1 and executed[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(test: TestFlakiness) -> tuple[Fraction, int, str]:
    return (-test.flakiness_score, -test.failures, test.identifier)


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Aggregate per-run case results, given oldest run first.

    A test absent from a run simply has no outcome for it; a test repeated
    within a run contributes each occurrence in document order.
    """
    outcomes: dict[str, list[CaseResult]] = {}
    for run in runs:
        for case in run:
            outcomes.setdefault(case.identifier, []).append(case)

    tests: list[TestFlakiness] = []
    unexecuted: list[str] = []
    for identifier, cases in outcomes.items():
        executed = [case.status for case in cases if case.status != SKIPPED]
        if not executed:
            unexecuted.append(identifier)
            continue
        transitions = sum(
            1 for before, after in zip(executed, executed[1:]) if before != after
        )
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(executed, transitions),
                passes=executed.count(PASSED),
                failures=executed.count(FAILED),
                skips=len(cases) - len(executed),
                transitions=transitions,
                duration_p95=_p95(
                    [
                        case.duration
                        for case in cases
                        if case.status != SKIPPED and case.duration is not None
                    ]
                ),
            )
        )

    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(sorted(tests, key=_rank_key)),
        unexecuted=tuple(sorted(unexecuted)),
    )


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest first) and classify their tests."""
    return classify_runs([parse_junit_run(text) for text in xml_texts])


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-ready mapping; fractions are ``"numerator/denominator"``."""
    counts = {
        name: 0 for name in (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS)
    }
    for test in report.tests:
        counts[test.classification] += 1
    return {
        "run_count": report.run_count,
        "summary": counts,
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "passes": test.passes,
                "failures": test.failures,
                "skips": test.skips,
                "executions": test.executions,
                "transitions": test.transitions,
                "pass_rate": _fraction_text(test.pass_rate),
                "flakiness_score": _fraction_text(test.flakiness_score),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
        "unexecuted": list(report.unexecuted),
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as sorted, indented JSON ending in a newline."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render a Markdown triage table in rank order."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Failures | Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        p95 = "-" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | `{_markdown_cell(test.identifier)}` | {test.classification}"
            f" | {float(test.pass_rate):.2%} ({_fraction_text(test.pass_rate)})"
            f" | {test.failures} | {_fraction_text(test.flakiness_score)} | {p95} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - |")
    if report.unexecuted:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_markdown_cell(name)}`" for name in report.unexecuted)
    return "\n".join(lines) + "\n"
