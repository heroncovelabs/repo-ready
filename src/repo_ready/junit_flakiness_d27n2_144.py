"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

:func:`parse_junit_xml` turns one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) into a tuple of :class:`TestCaseResult` records.  Parsing uses
:mod:`xml.etree.ElementTree` with a target whose ``doctype()`` method refuses
the document.  The parser itself reports every DOCTYPE, which is the only place
entities can be declared.  This covers encodings the parser detects on its own,
such as UTF-16 without a byte order mark, so no byte or text pre-scan is needed.
Such documents raise :class:`UnsafeJUnitXMLError` before any entity is defined.

:func:`analyze_runs` takes the parsed results of ordered CI runs (oldest first)
and classifies every test that was executed at least once:

``stable_pass``
    Every executed outcome was a pass.
``stable_fail``
    Every executed outcome was a failure.
``newly_regressed``
    The executed outcomes are passes followed by failures (one pass-to-fail
    transition, ending in a failure).
``flaky``
    Any other mix of passes and failures.

Skipped outcomes are not evidence of pass or failure, so they are excluded from
classification and pass rates.  Tests that were only ever skipped are listed in
``skipped_only`` instead.

:func:`to_json` and :func:`to_markdown` render the report.  Tests are ranked by
flip rate (outcome changes between consecutive executed runs, divided by the
number of consecutive pairs), then failure count, then identifier.  Output is
independent of the order of XML attributes and of dictionary iteration.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})


class JUnitParseError(ValueError):
    """The JUnit XML is malformed or does not have the expected structure."""


class UnsafeJUnitXMLError(JUnitParseError):
    """The JUnit XML contains a DOCTYPE, so it is refused before parsing."""


@dataclass(frozen=True)
class TestCaseResult:
    """The outcome of one ``<testcase>`` in one report.

    ``identifier`` is ``classname.name`` (or ``name`` without a classname).
    ``status`` is :data:`PASSED`, :data:`FAILED` or :data:`SKIPPED`.
    ``duration_s`` is the ``time`` attribute in seconds (``0.0`` when absent).
    """

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration_s: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated multi-run statistics and classification for one test."""

    identifier: str
    classification: str
    observations: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flip_rate: float
    p95_duration_s: float


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`.

    ``tests`` is ranked for triage (most flaky, then most failures, then
    identifier).  ``skipped_only`` is the sorted list of identifiers that were
    never executed in any run.
    """

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


class _RefuseDoctypeTarget(ET.TreeBuilder):
    """Tree builder that makes the parser fail on any DOCTYPE declaration."""

    def doctype(self, name, pubid, system):  # noqa: D401 - parser callback
        raise UnsafeJUnitXMLError("DOCTYPE declarations are not allowed")


def parse_junit_xml(source: bytes | str) -> tuple[TestCaseResult, ...]:
    """Parse one JUnit XML report into outcomes in document order.

    Raises :class:`UnsafeJUnitXMLError` if the document contains a DOCTYPE and
    :class:`JUnitParseError` for malformed XML, an unexpected root element, or
    invalid test case attributes.  Error messages never echo the input.
    """
    if not isinstance(source, (bytes, str)):
        raise TypeError("source must be bytes or str")
    parser = ET.XMLParser(target=_RefuseDoctypeTarget())
    try:
        parser.feed(source)
        root = parser.close()
    except UnsafeJUnitXMLError:
        raise
    except ET.ParseError as exc:
        raise JUnitParseError("malformed JUnit XML") from exc

    if not isinstance(root, ET.Element) or root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError("root element must be testsuites or testsuite")
    return tuple(_parse_testcase(element) for element in root.iter("testcase"))


def _parse_testcase(element: ET.Element) -> TestCaseResult:
    name = element.get("name")
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = element.get("classname") or ""
    identifier = f"{classname}.{name}" if classname else name

    tags = {child.tag for child in element}
    if tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in tags:
        status = SKIPPED
    else:
        status = PASSED

    raw_time = element.get("time")
    duration = 0.0
    if raw_time is not None and raw_time.strip():
        try:
            duration = float(raw_time)
        except ValueError as exc:
            raise JUnitParseError("testcase time is not a number") from exc
        if not math.isfinite(duration) or duration < 0:
            raise JUnitParseError("testcase time must be finite and non-negative")
    return TestCaseResult(identifier=identifier, status=status, duration_s=duration)


def _p95(sorted_values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sorted sequence."""
    rank = (95 * len(sorted_values) + 99) // 100  # ceil(0.95 * n), 1-based
    return sorted_values[rank - 1]


def _classify(outcomes: Sequence[bool]) -> str:
    """Classify a non-empty sequence of executed outcomes (True = passed)."""
    if all(outcomes):
        return STABLE_PASS
    if not any(outcomes):
        return STABLE_FAIL
    passes = sum(outcomes)
    if all(outcomes[:passes]) and not any(outcomes[passes:]):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Iterable[Iterable[TestCaseResult]]) -> FlakinessReport:
    """Aggregate ordered CI runs (oldest first) into a :class:`FlakinessReport`.

    Each run is an iterable of :class:`TestCaseResult`, typically the output of
    :func:`parse_junit_xml`.  An empty run counts towards ``run_count`` and adds
    no observations.  Raises ``TypeError`` for entries that are not results.
    """
    observations: dict[str, list[TestCaseResult]] = {}
    run_count = 0
    for run in runs:
        run_count += 1
        for case in run:
            if not isinstance(case, TestCaseResult):
                raise TypeError("runs must contain TestCaseResult records")
            observations.setdefault(case.identifier, []).append(case)

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in sorted(observations):
        seen = observations[identifier]
        executed = [case for case in seen if case.status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        outcomes = [case.status == PASSED for case in executed]
        passed = sum(outcomes)
        failed = len(outcomes) - passed
        transitions = sum(
            1 for previous, current in zip(outcomes, outcomes[1:]) if previous != current
        )
        pairs = len(outcomes) - 1
        durations = sorted(case.duration_s for case in executed)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(outcomes),
                observations=len(seen),
                executed=len(outcomes),
                passed=passed,
                failed=failed,
                skipped=len(seen) - len(outcomes),
                pass_rate=passed / len(outcomes),
                flip_rate=transitions / pairs if pairs else 0.0,
                p95_duration_s=_p95(durations),
            )
        )

    tests.sort(key=lambda test: (-test.flip_rate, -test.failed, test.identifier))
    return FlakinessReport(
        run_count=run_count,
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def to_json(report: FlakinessReport) -> str:
    """Render ``report`` as JSON with sorted keys and ranked tests."""
    document = {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "observations": test.observations,
                "executed": test.executed,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": test.pass_rate,
                "flip_rate": test.flip_rate,
                "p95_duration_s": test.p95_duration_s,
            }
            for test in report.tests
        ],
    }
    return json.dumps(document, sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table ranked by flakiness."""
    lines = [
        f"Runs analysed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Passed/Executed | Failed | Skipped "
        "| Flip rate | p95 (s) |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(test.identifier)} | {test.classification} "
            f"| {test.passed}/{test.executed} | {test.failed} | {test.skipped} "
            f"| {test.flip_rate!r} | {test.p95_duration_s!r} |"
        )
    if report.skipped_only:
        lines.append("")
        lines.append("Skipped in every run: " + ", ".join(
            _md_cell(identifier) for identifier in report.skipped_only
        ))
    return "\n".join(lines) + "\n"
