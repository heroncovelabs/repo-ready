"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

Each CI run is a JUnit XML document.  :func:`parse_junit_run` turns one document
into per-test outcomes (status and duration), and :func:`classify_runs` looks at
the ordered sequence of runs and labels every test as one of:

* ``stable_pass``      - every executed run passed;
* ``stable_fail``      - every executed run failed;
* ``newly_regressed``  - earlier executed runs passed and the latest executed
  run failed (a single pass-to-fail transition at the end);
* ``flaky``            - the executed outcomes changed status in some other way;
* ``skipped``          - the test was only ever skipped, so it has no executed
  outcome to classify.

Skipped outcomes are excluded from pass rates and classification.  Pass rate is
``passed / executed`` rounded to four decimals; duration p95 uses the
nearest-rank method over the durations of the executed outcomes.

XML is parsed with :mod:`xml.etree.ElementTree`; documents declaring a DOCTYPE
are rejected before parsing so no entities are defined or expanded.  Failure
messages and captured output are not retained.
"""

from __future__ import annotations

import json
import math
import re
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
SKIPPED_ONLY = "skipped"

CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED_ONLY)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)


@dataclass(frozen=True)
class RunCase:
    """One test case in one run: identifier, status and optional duration."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float | None


@dataclass(frozen=True)
class TestHistory:
    """Aggregated multi-run result for one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    transitions: int
    duration_p95: float | None
    failing_runs: int


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen across the ordered runs."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestHistory, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests in each classification, all keys always present."""
        return {
            label: sum(1 for test in self.tests if test.classification == label)
            for label in CLASSIFICATIONS
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Return a finite, non-negative duration in seconds, or ``None``."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _case_outcome(testcase: ET.Element) -> RunCase:
    """Classify one ``<testcase>`` element."""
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
    return RunCase(
        identifier=identifier,
        status=status,
        duration=_parse_duration(testcase.get("time")),
    )


def parse_junit_run(xml_text: str) -> tuple[RunCase, ...]:
    """Parse one JUnit XML run into its test cases, in document order.

    Every ``<testcase>`` element is included regardless of nesting; XML
    namespaces are ignored.  A ``<failure>`` or ``<error>`` child makes the
    case failed, a ``<skipped>`` child makes it skipped, and otherwise it passed.
    Empty or whitespace-only input yields no cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or is not well-formed.
            The message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _DOCTYPE_RE.match(text):
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _case_outcome(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> tuple[str, int]:
    """Classify executed statuses (oldest first); return label and transitions."""
    if not statuses:
        return SKIPPED_ONLY, 0
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    if all(status == PASSED for status in statuses):
        return STABLE_PASS, transitions
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL, transitions
    earlier, latest = statuses[:-1], statuses[-1]
    if latest == FAILED and earlier and all(s == PASSED for s in earlier):
        return NEWLY_REGRESSED, transitions
    return FLAKY, transitions


def _history(identifier: str, outcomes: Sequence[RunCase]) -> TestHistory:
    """Build the history of one identifier from its outcomes, oldest first."""
    executed = [case for case in outcomes if case.status != SKIPPED]
    statuses = [case.status for case in executed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    classification, transitions = _classify(statuses)
    pass_rate = round(passed / len(executed), 4) if executed else None
    durations = [case.duration for case in executed if case.duration is not None]
    return TestHistory(
        identifier=identifier,
        classification=classification,
        runs=len(executed),
        passed=passed,
        failed=failed,
        skipped=len(outcomes) - len(executed),
        pass_rate=pass_rate,
        transitions=transitions,
        duration_p95=_p95(durations),
        failing_runs=failed,
    )


def classify_runs(runs: Iterable[Sequence[RunCase]]) -> FlakinessReport:
    """Classify every test across ordered runs of parsed cases.

    ``runs`` is ordered oldest first; each element is the tuple returned by
    :func:`parse_junit_run`.  Skipped outcomes do not count as executed runs.
    Tests are ranked by transitions (most first), then failing runs (most
    first), then identifier, so the output order is deterministic.

    Raises:
        TypeError: if a run is not a sequence of :class:`RunCase` objects.
    """
    ordered_runs: list[tuple[RunCase, ...]] = []
    for run in runs:
        if isinstance(run, (str, bytes)) or not isinstance(run, Sequence):
            raise TypeError("each run must be a sequence of RunCase objects")
        for case in run:
            if not isinstance(case, RunCase):
                raise TypeError("each run must be a sequence of RunCase objects")
        ordered_runs.append(tuple(run))

    outcomes: dict[str, list[RunCase]] = {}
    for run in ordered_runs:
        for case in run:
            outcomes.setdefault(case.identifier, []).append(case)

    histories = [
        _history(identifier, cases) for identifier, cases in outcomes.items()
    ]
    histories.sort(key=lambda t: (-t.transitions, -t.failing_runs, t.identifier))
    return FlakinessReport(run_count=len(ordered_runs), tests=tuple(histories))


def _json_value(value: float | None) -> float | None:
    return None if value is None else value


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "counts": report.counts(),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "runs": test.runs,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": _json_value(test.pass_rate),
                "transitions": test.transitions,
                "duration_p95": _json_value(test.duration_p95),
                "failing_runs": test.failing_runs,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked in the same order as the report."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| # | Test | Classification | Pass rate | Failed | Transitions | Duration p95 (s) |",
        "|---|------|----------------|-----------|--------|-------------|------------------|",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {test.identifier} | {test.classification} | "
            f"{_fmt(test.pass_rate)} | {test.failed} | {test.transitions} | "
            f"{_fmt(test.duration_p95)} |"
        )
    return "\n".join(lines) + "\n"
