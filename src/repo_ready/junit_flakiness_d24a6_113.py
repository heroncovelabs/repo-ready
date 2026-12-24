"""Classify flaky tests from JUnit XML reports collected over several CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree` into per-case results
(identifier, status and duration).  Documents containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration anywhere are rejected before parsing, so no entity is
ever defined or expanded.

Runs are aggregated in the order given (oldest first).  Skipped cases do not
count towards pass rates or durations; a test that was skipped in every run is
left out of the report.  Each remaining test is classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that is still failing in the latest run;
* ``flaky`` -- any other mix of passes and failures.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method.  Reports are ranked by flakiness (number of
outcome flips between consecutive executed runs), then failure count, then
test identifier, so the JSON and Markdown output is fully deterministic.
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one ``<testcase>`` in a single run."""

    test_id: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, test_id: str) -> float:
    """Parse a ``time`` attribute in seconds; a missing value counts as zero."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {test_id!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time for test {test_id!r}")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    duration = _parse_duration(testcase.get("time"), test_id)
    return CaseResult(test_id=test_id, status=status, duration=duration)


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    The root element must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected and XML namespaces are ignored.  A case with a
    ``<failure>`` or ``<error>`` child failed, one with a ``<skipped>`` child
    was skipped, and any other case passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root or an invalid ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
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


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of ``durations``."""
    ordered = sorted(durations)
    rank = math.ceil(len(ordered) * 95 / 100)
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a test from its executed outcomes, oldest first."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(status == FAILED for status in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(
    runs: Sequence[Sequence[CaseResult]],
) -> tuple[TestFlakiness, ...]:
    """Aggregate ordered runs (oldest first) into ranked per-test results.

    A test absent from a run simply has no outcome for it.  Results are sorted
    by flips (descending), failures (descending), then test identifier.
    """
    history: dict[str, list[CaseResult]] = {}
    for run in runs:
        for case in run:
            history.setdefault(case.test_id, []).append(case)

    results = []
    for test_id, cases in history.items():
        executed = [case for case in cases if case.status != SKIPPED]
        if not executed:
            continue
        statuses = [case.status for case in executed]
        passed = statuses.count(PASSED)
        results.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(statuses),
                outcomes=tuple(case.status for case in cases),
                passed=passed,
                failed=len(statuses) - passed,
                skipped=len(cases) - len(executed),
                flips=sum(a != b for a, b in zip(statuses, statuses[1:])),
                pass_rate=Fraction(passed, len(statuses)),
                duration_p95=_p95([case.duration for case in executed]),
            )
        )
    results.sort(key=lambda r: (-r.flips, -r.failed, r.test_id))
    return tuple(results)


def classify_reports(xml_reports: Sequence[str]) -> tuple[TestFlakiness, ...]:
    """Parse ordered JUnit XML reports (oldest first) and classify them."""
    return classify_runs([parse_junit_xml(text) for text in xml_reports])


def to_json(results: Sequence[TestFlakiness]) -> str:
    """Render ranked results as deterministic, key-sorted JSON."""
    payload = [
        {
            "rank": rank,
            "test_id": r.test_id,
            "classification": r.classification,
            "outcomes": list(r.outcomes),
            "passed": r.passed,
            "failed": r.failed,
            "skipped": r.skipped,
            "flips": r.flips,
            "pass_rate": str(r.pass_rate),
            "duration_p95": r.duration_p95,
        }
        for rank, r in enumerate(results, start=1)
    ]
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(results: Sequence[TestFlakiness]) -> str:
    """Render ranked results as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failed | Flips "
        "| Skipped | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, r in enumerate(results, start=1):
        lines.append(
            f"| {rank} | {_md_cell(r.test_id)} | {r.classification} "
            f"| {r.passed}/{r.executed} ({float(r.pass_rate):.2%}) "
            f"| {r.failed} | {r.flips} | {r.skipped} | {r.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
