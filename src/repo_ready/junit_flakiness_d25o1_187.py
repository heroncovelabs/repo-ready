"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_run`` turns one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``) into per-test results.  Parsing uses
:mod:`xml.etree.ElementTree`; any document containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration is rejected before parsing, so entities are never
defined or expanded.  Malformed documents also raise ``ValueError``.

``classify_runs`` aggregates results from runs given oldest first.  Skipped
runs and runs where a test is absent carry no signal; the remaining executed
outcomes, in run order, decide the classification:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: the test never executed, so there is no signal at all.

Pass rates and flip rates are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method, so it is always an observed
duration.  Results are ranked by flip rate, then failure count (both
descending), then test id, and render to byte-stable JSON and Markdown.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
NEVER_EXECUTED = "skipped"

# Precedence when one test id appears more than once in a single run.
_STATUS_PRECEDENCE = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_RATE_DIGITS = 4
_DURATION_DIGITS = 6


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome of one test across all runs.

    ``history`` has one character per run: ``P`` passed, ``F`` failed,
    ``S`` skipped, ``-`` absent.  ``pass_rate`` and ``duration_p95`` are
    ``None`` when the test never executed.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: str
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction | None
    flip_rate: Fraction
    duration_p95: float | None


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    """Parse a ``time`` attribute; a missing value counts as zero."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("invalid testcase time attribute")
    return duration


def _case_result(testcase: ET.Element) -> tuple[str, CaseResult]:
    """Return the identifier and result of one ``<testcase>`` element."""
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
    return identifier, CaseResult(status, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into ``{test id: CaseResult}``.

    The test id is ``classname.name`` (or just ``name``).  If an id occurs
    more than once, a failure outranks a pass, which outranks a skip, and the
    longest duration is kept.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed, has a root other than ``testsuites``/``testsuite``,
            or holds an invalid ``time`` attribute.  Messages never include
            document content.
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
        identifier, result = _case_result(element)
        previous = results.get(identifier)
        if previous is not None:
            status = max(previous.status, result.status, key=_STATUS_PRECEDENCE.__getitem__)
            result = CaseResult(status, max(previous.duration, result.duration))
        results[identifier] = result
    return results


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(len(ordered) * 0.95) - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify the executed (pass/fail) outcomes of one test, oldest first."""
    if not executed:
        return NEVER_EXECUTED
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, results: Sequence[CaseResult | None]) -> TestFlakiness:
    """Aggregate one test's per-run results into a :class:`TestFlakiness`."""
    present = [result for result in results if result is not None]
    executed = [result for result in present if result.status != SKIPPED]
    statuses = [result.status for result in executed]
    passed = statuses.count(PASSED)
    flips = sum(1 for before, after in zip(statuses, statuses[1:]) if before != after)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(statuses),
        history="".join(
            _HISTORY_CODES[result.status if result is not None else None] for result in results
        ),
        passed=passed,
        failed=len(statuses) - passed,
        skipped=len(present) - len(executed),
        pass_rate=Fraction(passed, len(statuses)) if statuses else None,
        flip_rate=Fraction(flips, len(statuses) - 1) if len(statuses) > 1 else Fraction(0),
        duration_p95=_p95([result.duration for result in executed]),
    )


def classify_runs(runs: Sequence[Mapping[str, CaseResult]]) -> tuple[TestFlakiness, ...]:
    """Classify every test seen in ``runs`` (ordered oldest first).

    The result is ranked by flip rate, then failure count (both descending),
    then test id.
    """
    identifiers = sorted({identifier for run in runs for identifier in run})
    results = [
        _aggregate(identifier, [run.get(identifier) for run in runs])
        for identifier in identifiers
    ]
    return tuple(sorted(results, key=lambda r: (-r.flip_rate, -r.failed, r.identifier)))


def analyze_junit_runs(xml_texts: Sequence[str]) -> tuple[TestFlakiness, ...]:
    """Parse JUnit XML reports (ordered oldest first) and classify the tests."""
    return classify_runs([parse_junit_run(text) for text in xml_texts])


def _round_rate(rate: Fraction | None) -> float | None:
    return None if rate is None else round(float(rate), _RATE_DIGITS)


def _round_duration(duration: float | None) -> float | None:
    return None if duration is None else round(duration, _DURATION_DIGITS)


def render_json(results: Sequence[TestFlakiness]) -> str:
    """Render ranked results as deterministic JSON with sorted keys."""
    payload = {
        "tests": [
            {
                "rank": rank,
                "id": result.identifier,
                "classification": result.classification,
                "history": result.history,
                "passed": result.passed,
                "failed": result.failed,
                "skipped": result.skipped,
                "pass_rate": _round_rate(result.pass_rate),
                "flip_rate": _round_rate(result.flip_rate),
                "duration_p95_s": _round_duration(result.duration_p95),
            }
            for rank, result in enumerate(results, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _format_optional(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def render_markdown(results: Sequence[TestFlakiness]) -> str:
    """Render ranked results as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | History | Pass rate | Flip rate"
        " | Failed | Skipped | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, result in enumerate(results, start=1):
        test_id = result.identifier.replace("|", "\\|")
        pass_rate = _format_optional(_round_rate(result.pass_rate), ".2%")
        flip_rate = format(_round_rate(result.flip_rate), ".2%")
        p95 = _format_optional(result.duration_p95, ".3f")
        lines.append(
            f"| {rank} | `{test_id}` | {result.classification} | {result.history}"
            f" | {pass_rate} | {flip_rate} | {result.failed} | {result.skipped} | {p95} |"
        )
    return "\n".join(lines) + "\n"
