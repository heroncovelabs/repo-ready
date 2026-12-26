"""Aggregate JUnit XML reports from ordered CI runs and classify flaky tests.

Each run is a JUnit XML document parsed with :mod:`xml.etree.ElementTree`.
Documents containing a ``<!DOCTYPE>`` declaration or any ``<!ENTITY``
declaration are rejected before parsing (fail-closed), so no entities are
defined or expanded.

Per test identifier (``classname.name``) the outcomes across the ordered runs
are classified as:

* ``stable_fail``: every executed run failed;
* ``stable_pass``: every executed run passed;
* ``newly_regressed``: earlier executed runs all passed and the latest
  executed run failed;
* ``flaky``: any other mix of passed and failed executed runs.

A run in which a test is skipped does not count as executed.  A test skipped
in every run is listed in ``skipped_only`` instead of being classified.

Pass rates are exact :class:`fractions.Fraction` values over executed runs.
Duration p95 uses the nearest-rank method over the durations of executed runs.
Tests are ranked by number of status transitions, then failure count, then
identifier, so the output is fully deterministic.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_PROLOG_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)


@dataclass(frozen=True)
class RunCase:
    """One test case as observed in a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated multi-run verdict for one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed_runs: int
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of all tests seen across the ordered runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    """Return a finite, non-negative duration; missing means 0.0."""
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time for test {identifier!r}")
    return value


def _case_status(testcase: ET.Element) -> str:
    """Return PASSED, FAILED or SKIPPED for one ``<testcase>`` element."""
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def parse_run_cases(xml_text: str) -> tuple[RunCase, ...]:
    """Parse one JUnit XML run into one :class:`RunCase` per test identifier.

    Every ``<testcase>`` is counted regardless of nesting; namespaces are
    ignored.  Repeated identifiers within a run collapse: failed if any
    occurrence failed, otherwise passed if any occurrence passed, otherwise
    skipped.  Durations of repeated occurrences are summed.  The result is
    sorted by identifier.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: on a DOCTYPE/ENTITY declaration, malformed XML, or an
            invalid ``time`` attribute.  Messages never include document text.
    """
    if not isinstance(xml_text, str):
        raise TypeError("run XML must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _PROLOG_DOCTYPE_RE.match(text) or "<!ENTITY" in text:
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    collected: dict[str, tuple[str, float]] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
        status = _case_status(element)
        duration = _parse_duration(element.get("time"), identifier)
        if identifier in collected:
            prev_status, prev_duration = collected[identifier]
            status = _merge_status(prev_status, status)
            duration += prev_duration
        collected[identifier] = (status, duration)

    return tuple(
        RunCase(identifier=ident, status=status, duration=duration)
        for ident, (status, duration) in sorted(collected.items())
    )


def _merge_status(first: str, second: str) -> str:
    """Combine two outcomes of the same test within one run."""
    if FAILED in (first, second):
        return FAILED
    if PASSED in (first, second):
        return PASSED
    return SKIPPED


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence of durations."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n), at least 1
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed PASSED/FAILED outcomes."""
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if len(statuses) >= 2 and statuses[-1] == FAILED and all(
        status == PASSED for status in statuses[:-1]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _build_test(identifier: str, observations: Sequence[RunCase]) -> TestFlakiness:
    """Aggregate one identifier's observations in run order."""
    skipped = sum(1 for obs in observations if obs.status == SKIPPED)
    executed = [obs for obs in observations if obs.status != SKIPPED]
    statuses = [obs.status for obs in executed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(statuses),
        executed_runs=len(executed),
        passed=passed,
        failed=failed,
        skipped=skipped,
        transitions=transitions,
        pass_rate=Fraction(passed, len(executed)),
        duration_p95=_p95([obs.duration for obs in executed]),
    )


def classify_runs(run_xml_texts: Sequence[str]) -> FlakinessReport:
    """Classify tests across ordered JUnit XML runs (oldest first).

    Args:
        run_xml_texts: one JUnit XML document per CI run, in chronological
            order.  An empty sequence yields an empty report.

    Returns:
        A :class:`FlakinessReport`.  ``tests`` is ranked by number of status
        transitions (descending), then failure count (descending), then
        identifier (ascending).  ``skipped_only`` lists sorted identifiers
        that were skipped in every run where they appeared and never executed.

    Raises:
        TypeError: if ``run_xml_texts`` is a string or contains a non-string.
        ValueError: if any run is rejected by :func:`parse_run_cases`.
    """
    if isinstance(run_xml_texts, (str, bytes)) or not isinstance(
        run_xml_texts, Sequence
    ):
        raise TypeError("run_xml_texts must be a sequence of XML strings")
    per_run = [parse_run_cases(text) for text in run_xml_texts]

    history: dict[str, list[RunCase]] = {}
    for cases in per_run:
        for case in cases:
            history.setdefault(case.identifier, []).append(case)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        observations = history[identifier]
        if all(obs.status == SKIPPED for obs in observations):
            skipped_only.append(identifier)
        else:
            tests.append(_build_test(identifier, observations))

    tests.sort(key=lambda t: (-t.transitions, -t.failed, t.identifier))
    return FlakinessReport(
        run_count=len(per_run),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def _rate_text(rate: Fraction) -> str:
    """Render an exact fraction as ``numerator/denominator``."""
    return f"{rate.numerator}/{rate.denominator}"


def report_to_json(report: FlakinessReport) -> str:
    """Serialize a report to deterministic, key-sorted JSON.

    Pass rates are exact ``"numerator/denominator"`` strings; durations are
    floats in seconds.
    """
    payload = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "executed_runs": test.executed_runs,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "transitions": test.transitions,
                "pass_rate": _rate_text(test.pass_rate),
                "duration_p95": test.duration_p95,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a report as a Markdown triage table, in ranked order."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Transitions | Duration p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {test.identifier} | {test.classification} | "
            f"{_rate_text(test.pass_rate)} | {test.failed} | "
            f"{test.transitions} | {test.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines.append("")
        lines.append("Skipped in every run: " + ", ".join(report.skipped_only))
    return "\n".join(lines) + "\n"
