"""Multi-run JUnit XML aggregation with a deterministic flaky-test classifier.

Each CI run is a JUnit XML document.  :func:`parse_junit_xml` turns one
document into a list of :class:`TestResult` records (identifier, status,
duration).  :func:`analyze_runs` takes the parsed runs *in CI order* and
classifies every test that was executed at least once as:

``stable_pass``
    every executed run passed.
``stable_fail``
    every executed run failed.
``newly_regressed``
    the test passed in earlier executed runs, and the latest executed run is
    the first failure: exactly one failure, at the end of the history, after
    at least one pass.
``flaky``
    both passes and failures were observed and the history is not a clean
    regression (for example pass/fail alternation, or a recovery after a
    failure).

Skipped runs and runs where the test is absent are not executed and do not
count towards pass rates or transitions.  Tests that were only ever skipped or
absent are not classified; they are reported as ``unclassified_tests``.

Pass rates are exact :class:`fractions.Fraction` values; the JSON output also
carries them as ``"n/d"`` strings.  Duration p95 uses the nearest-rank method
over the durations of executed runs.

Security: DOCTYPE and ENTITY declarations are rejected before parsing, so no
entity is ever defined or expanded.  Error messages never echo document
content.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSES = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
# Fail closed: any DTD markup (DOCTYPE or ENTITY) anywhere in the payload.
_DTD_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class TestResult:
    """One test case outcome within one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float = 0.0


@dataclass(frozen=True)
class TestStats:
    """Aggregated multi-run statistics and classification for one test."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs_seen: int
    executed_runs: int
    passes: int
    failures: int
    transitions: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float

    @property
    def pass_rate_text(self) -> str:
        return f"{self.pass_rate.numerator}/{self.pass_rate.denominator}"

    @property
    def flakiness_text(self) -> str:
        return f"{self.flakiness.numerator}/{self.flakiness.denominator}"


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests, ranked by flakiness then failure count."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestStats, ...]
    unclassified_tests: tuple[str, ...] = field(default=())


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        return 0.0
    if not math.isfinite(value) or value < 0:
        return 0.0
    return value


def _testcase_result(testcase: ET.Element) -> TestResult:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return TestResult(
        identifier=identifier,
        status=status,
        duration=_parse_duration(testcase.get("time")),
    )


def parse_junit_xml(xml_text: str) -> list[TestResult]:
    """Parse one JUnit XML report (``<testsuites>`` or ``<testsuite>`` root).

    Every ``<testcase>`` element is returned in document order.  A case with a
    ``<failure>`` or ``<error>`` child is failed, one with ``<skipped>`` is
    skipped, otherwise passed.  An empty or whitespace-only document, or a
    document with no test cases, yields an empty list.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            or is not well-formed XML.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return []
    if _DTD_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE/ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return [
        _testcase_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    ]


# --------------------------------------------------------------------------
# Aggregation and classification
# --------------------------------------------------------------------------


def _collapse_run(results: Iterable[TestResult]) -> dict[str, TestResult]:
    """Collapse duplicate identifiers within one run.

    Failed if any entry failed; otherwise skipped only if every entry was
    skipped; otherwise passed.  Durations are summed.
    """
    grouped: dict[str, list[TestResult]] = {}
    for result in results:
        grouped.setdefault(result.identifier, []).append(result)
    collapsed: dict[str, TestResult] = {}
    for identifier, entries in grouped.items():
        statuses = {entry.status for entry in entries}
        if FAILED in statuses:
            status = FAILED
        elif statuses == {SKIPPED}:
            status = SKIPPED
        else:
            status = PASSED
        collapsed[identifier] = TestResult(
            identifier=identifier,
            status=status,
            duration=sum(entry.duration for entry in entries),
        )
    return collapsed


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(95 * len(ordered) / 100)
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed PASSED/FAILED outcomes."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    failures = [i for i, status in enumerate(statuses) if status == FAILED]
    if (
        len(failures) == 1
        and failures[0] == len(statuses) - 1
        and failures[0] >= 1
    ):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Sequence[Iterable[TestResult]]) -> FlakinessReport:
    """Aggregate ordered CI runs and classify every executed test.

    ``runs`` must be in CI order, oldest first.  Each run is an iterable of
    :class:`TestResult`.
    """
    collapsed_runs = [_collapse_run(run) for run in runs]
    identifiers = sorted({ident for run in collapsed_runs for ident in run})

    classified: list[TestStats] = []
    unclassified: list[str] = []
    for identifier in identifiers:
        seen = [run[identifier] for run in collapsed_runs if identifier in run]
        executed = [r for r in seen if r.status != SKIPPED]
        if not executed:
            unclassified.append(identifier)
            continue
        statuses = [r.status for r in executed]
        passes = statuses.count(PASSED)
        failures = statuses.count(FAILED)
        transitions = sum(
            1 for a, b in zip(statuses, statuses[1:]) if a != b
        )
        flakiness = (
            Fraction(transitions, len(statuses) - 1)
            if len(statuses) > 1
            else Fraction(0)
        )
        classified.append(
            TestStats(
                identifier=identifier,
                classification=_classify(statuses),
                runs_seen=len(seen),
                executed_runs=len(executed),
                passes=passes,
                failures=failures,
                transitions=transitions,
                pass_rate=Fraction(passes, len(executed)),
                flakiness=flakiness,
                duration_p95=_p95([r.duration for r in executed]),
            )
        )

    classified.sort(
        key=lambda s: (-s.flakiness, -s.failures, s.identifier)
    )
    return FlakinessReport(
        run_count=len(collapsed_runs),
        tests=tuple(classified),
        unclassified_tests=tuple(unclassified),
    )


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def _round6(value: float) -> float:
    return round(value, 6)


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Plain-data form of ``report``, in rank order."""
    return {
        "run_count": report.run_count,
        "unclassified_tests": list(report.unclassified_tests),
        "tests": [
            {
                "identifier": s.identifier,
                "classification": s.classification,
                "runs_seen": s.runs_seen,
                "executed_runs": s.executed_runs,
                "passes": s.passes,
                "failures": s.failures,
                "transitions": s.transitions,
                "pass_rate": _round6(float(s.pass_rate)),
                "pass_rate_exact": s.pass_rate_text,
                "flakiness": _round6(float(s.flakiness)),
                "flakiness_exact": s.flakiness_text,
                "duration_p95": _round6(s.duration_p95),
            }
            for s in report.tests
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Deterministic JSON (sorted keys, fixed indentation)."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Deterministic Markdown triage table, ranked by flakiness then failures."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Runs | Pass rate | Failures "
        "| Flakiness | Duration p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, s in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(s.identifier)} | {s.classification} "
            f"| {s.executed_runs} | {s.pass_rate_text} | {s.failures} "
            f"| {s.flakiness_text} | {_round6(s.duration_p95):.6f} |"
        )
    if report.unclassified_tests:
        lines += [
            "",
            "Not classified (never executed): "
            + ", ".join(_md_cell(t) for t in report.unclassified_tests),
        ]
    return "\n".join(lines) + "\n"

