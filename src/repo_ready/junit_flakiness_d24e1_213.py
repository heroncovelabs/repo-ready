"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Documents
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

Outcomes are then aggregated per test identifier (``classname.name``) across
the runs, oldest first.  Skipped executions are counted but never influence
the classification; only passed and failed executions do:

* ``stable_pass`` - every executed run passed.
* ``stable_fail`` - every executed run failed.
* ``newly_regressed`` - one or more passing runs followed only by failures.
* ``flaky`` - any other mix of passes and failures.
* ``skipped`` - the test was seen but never executed.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method, so results never depend on float rounding.
Rendered JSON and Markdown are ranked by flakiness (number of pass/fail
flips), then failure count, then identifier, making the output byte-stable.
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
NOT_RUN = "skipped"

CLASSIFICATIONS = (NEWLY_REGRESSED, FLAKY, STABLE_FAIL, STABLE_PASS, NOT_RUN)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# Severity used to merge repeated executions of one test within a run.
_STATUS_RANK = {SKIPPED: 0, PASSED: 1, FAILED: 2}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` when it is
    missing or not a finite, non-negative number.
    """

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    outcomes: tuple[str | None, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction | None
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view; ``pass_rate`` is ``"n/d"``."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "outcomes": list(self.outcomes),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "flips": self.flips,
            "pass_rate": _format_fraction(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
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


def _case_result(testcase: ET.Element) -> CaseResult:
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
    """Parse one run's JUnit XML report into case results in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; empty suites yield
    an empty tuple.  A case with a ``<failure>`` or ``<error>`` child failed,
    one with a ``<skipped>`` child was skipped, and any other case passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document is empty, declares a DOCTYPE or ENTITY,
            is malformed, or has an unexpected root element.  Messages never
            include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        raise ValueError("JUnit XML report is empty")
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(cases: Iterable[CaseResult]) -> dict[str, CaseResult]:
    """Collapse repeated cases in one run: worst status, longest duration."""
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
    """Nearest-rank 95th percentile, computed with integer arithmetic."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    if not executed:
        return NOT_RUN
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def aggregate_runs(
    runs: Sequence[Sequence[CaseResult]],
) -> tuple[TestFlakiness, ...]:
    """Aggregate per-run case results (oldest run first) per test.

    ``outcomes`` holds one entry per run, ``None`` where the test was absent.
    Results are returned in triage order, see :func:`rank_key`.
    """
    merged_runs = [_merge_run(cases) for cases in runs]
    identifiers = sorted({ident for run in merged_runs for ident in run})

    results = []
    for identifier in identifiers:
        seen = [run.get(identifier) for run in merged_runs]
        present = [case for case in seen if case is not None]
        executed = [case.status for case in present if case.status != SKIPPED]
        passed = executed.count(PASSED)
        results.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(executed),
                outcomes=tuple(None if c is None else c.status for c in seen),
                passed=passed,
                failed=executed.count(FAILED),
                skipped=len(present) - len(executed),
                flips=sum(a != b for a, b in zip(executed, executed[1:])),
                pass_rate=Fraction(passed, len(executed)) if executed else None,
                duration_p95=_p95(
                    [
                        case.duration
                        for case in present
                        if case.status != SKIPPED and case.duration is not None
                    ]
                ),
            )
        )
    return tuple(sorted(results, key=rank_key))


def analyze_junit_runs(xml_texts: Sequence[str]) -> tuple[TestFlakiness, ...]:
    """Parse each report (oldest run first) and aggregate the results."""
    return aggregate_runs([parse_junit_run(text) for text in xml_texts])


def rank_key(result: TestFlakiness) -> tuple[int, int, str]:
    """Most flips first, then most failures, then identifier."""
    return (-result.flips, -result.failed, result.identifier)


def _format_fraction(value: Fraction | None) -> str | None:
    if value is None:
        return None
    return f"{value.numerator}/{value.denominator}"


def render_json(results: Iterable[TestFlakiness]) -> str:
    """Render ranked results plus per-classification counts as stable JSON."""
    ranked = sorted(results, key=rank_key)
    counts = {name: 0 for name in CLASSIFICATIONS}
    for result in ranked:
        counts[result.classification] += 1
    payload = {
        "summary": counts,
        "tests": [result.to_dict() for result in ranked],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(results: Iterable[TestFlakiness]) -> str:
    """Render ranked results as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Passed | Failed "
        "| Skipped | Flips | Duration p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, result in enumerate(sorted(results, key=rank_key), start=1):
        pass_rate = (
            "n/a"
            if result.pass_rate is None
            else f"{float(result.pass_rate) * 100:.2f}%"
        )
        p95 = "n/a" if result.duration_p95 is None else f"{result.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_escape_cell(result.identifier)} "
            f"| {result.classification} | {pass_rate} | {result.passed} "
            f"| {result.failed} | {result.skipped} | {result.flips} | {p95} |"
        )
    return "\n".join(lines) + "\n"
