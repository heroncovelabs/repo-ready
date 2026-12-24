"""Classify flaky tests across an ordered series of JUnit XML CI runs.

Each run is a JUnit XML document (``<testsuites>`` or a bare ``<testsuite>``)
parsed with :mod:`xml.etree.ElementTree`.  Documents containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before
parsing, so no entity is ever defined or expanded.

Runs are given oldest first.  Skipped cases do not count as executions.  From
the executed outcomes of each test the classifier derives:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures;
* ``skipped`` -- the test appeared but never executed.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method, so results never depend on float rounding.
Reports are ranked by outcome flips (flakiness), then failure count, then
test identifier, and rendered as deterministic JSON or a Markdown table.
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
NEVER_RUN = "skipped"

_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# Precedence used when one run reports the same test more than once.
_STATUS_RANK = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome from a single run."""

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction | None
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable mapping; ``pass_rate`` is ``"n/d"``."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "history": list(self.history),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "transitions": self.transitions,
            "pass_rate": _format_fraction(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute; missing means unknown, invalid is an error."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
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


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML run into its test case results, in document order.

    A suite without test cases yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has a root other than ``<testsuites>`` or
            ``<testsuite>``, or carries an invalid ``time`` attribute.  The
            message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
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


def _merge_run(cases: Sequence[CaseResult]) -> dict[str, CaseResult]:
    """Collapse duplicate identifiers in one run: worst status, longest time."""
    merged: dict[str, CaseResult] = {}
    for case in cases:
        previous = merged.get(case.identifier)
        if previous is None:
            merged[case.identifier] = case
            continue
        status = max(previous.status, case.status, key=_STATUS_RANK.__getitem__)
        durations = [d for d in (previous.duration, case.duration) if d is not None]
        merged[case.identifier] = CaseResult(
            case.identifier, status, max(durations) if durations else None
        )
    return merged


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` without samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in integer arithmetic
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify the chronological executed (non-skipped) outcomes of a test."""
    if not executed:
        return NEVER_RUN
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _ranking_key(stats: TestFlakiness) -> tuple[int, int, str]:
    return (-stats.transitions, -stats.failures, stats.identifier)


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> tuple[TestFlakiness, ...]:
    """Aggregate ordered runs (oldest first) into ranked per-test statistics.

    A test absent from a run simply has no entry for that run.  Durations of
    executed cases feed the p95; skipped cases count only toward ``skips``.
    """
    merged_runs = [_merge_run(cases) for cases in runs]
    identifiers = sorted({name for run in merged_runs for name in run})

    results = []
    for identifier in identifiers:
        appearances = [run[identifier] for run in merged_runs if identifier in run]
        executed = [case for case in appearances if case.status != SKIPPED]
        statuses = [case.status for case in executed]
        passes = statuses.count(PASSED)
        results.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(statuses),
                history=tuple(case.status for case in appearances),
                passes=passes,
                failures=statuses.count(FAILED),
                skips=len(appearances) - len(executed),
                transitions=sum(a != b for a, b in zip(statuses, statuses[1:])),
                pass_rate=Fraction(passes, len(statuses)) if statuses else None,
                duration_p95=_p95(
                    [case.duration for case in executed if case.duration is not None]
                ),
            )
        )
    return tuple(sorted(results, key=_ranking_key))


def analyze_junit_runs(xml_runs: Sequence[str]) -> tuple[TestFlakiness, ...]:
    """Parse ordered JUnit XML documents and classify their tests."""
    return classify_runs([parse_junit_xml(text) for text in xml_runs])


def _format_fraction(value: Fraction | None) -> str | None:
    if value is None:
        return None
    return f"{value.numerator}/{value.denominator}"


def render_json(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as deterministic JSON with sorted keys."""
    payload = {"tests": [stats.to_dict() for stats in report]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: Sequence[TestFlakiness]) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, stats in enumerate(report, start=1):
        pass_rate = _format_fraction(stats.pass_rate) or "n/a"
        p95 = "n/a" if stats.duration_p95 is None else f"{stats.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_markdown_cell(stats.identifier)} | {stats.classification}"
            f" | {pass_rate} | {stats.failures} | {stats.transitions} | {p95} |"
        )
    return "\n".join(lines) + "\n"
