"""Aggregate JUnit XML reports from ordered CI runs and classify flaky tests.

Each CI run is one JUnit XML document (a ``<testsuites>`` or ``<testsuite>``
root).  Documents are validated through
:func:`repo_ready.junit_parser.parse_junit_xml`, so any document carrying a
``<!DOCTYPE>`` declaration is rejected before it is parsed.

Per run, a test identifier is ``passed`` when any of its cases passed,
``failed`` when any of its cases failed (failure wins), and ignored when every
case was skipped.  Across the ordered runs (oldest first) a test is classified
as:

* ``stable_pass``: observed at least once and never failed;
* ``stable_fail``: observed at least once and never passed;
* ``newly_regressed``: passed in every earlier observed run, at least one
  earlier run, and failed in the latest observed run;
* ``flaky``: any other mix of passes and failures.

Tests skipped in every run are not classified.  The pass rate is
``passed_runs / observed_runs`` over non-skipped runs.  Flakiness is the
number of changes between adjacent observed outcomes divided by
``observed_runs - 1`` (``0`` when only one run was observed).  The p95
duration is the nearest-rank 95th percentile of the ``time`` attributes of
the non-skipped executions (``0.0`` when there are none).

Output is deterministic: tests are ranked by flakiness, then failed-run count
(both descending), then identifier.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from repo_ready.junit_parser import FAILED, PASSED, SKIPPED, parse_junit_xml

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_P95_PERCENT = 95


@dataclass(frozen=True)
class TestFlakiness:
    """The classification of one test identifier across the ordered runs.

    ``pass_rate`` and ``flakiness`` are exact :class:`~fractions.Fraction`
    values.  ``p95_duration`` is in seconds (``0.0`` when no timing exists).
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    observed_runs: int
    passed_runs: int
    failed_runs: int
    pass_rate: Fraction
    flakiness: Fraction
    p95_duration: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests for a sequence of CI runs, ranked most flaky first."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestFlakiness, ...]

    def count(self, classification: str) -> int:
        """Return how many tests received ``classification``."""
        return sum(1 for test in self.tests if test.classification == classification)


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(element: ET.Element) -> float | None:
    """Return the ``time`` attribute of a testcase, or ``None`` if absent.

    Raises:
        ValueError: if the attribute is not a finite, non-negative number.
    """
    raw = element.get("time")
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid testcase time attribute: {raw!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"testcase time must be finite and non-negative: {raw!r}")
    return value


def _run_outcomes(xml_text: str) -> dict[str, tuple[str, tuple[float, ...]]]:
    """Map each identifier in one run to its merged status and durations.

    A run status is ``failed`` if any case failed, otherwise ``passed`` if any
    case passed, otherwise ``skipped``.  Durations come from non-skipped cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the XML is rejected or a time attribute is invalid.
    """
    summary = parse_junit_xml(xml_text)  # validates DOCTYPE and well-formedness
    if not summary.cases:
        return {}
    root = ET.fromstring(xml_text.lstrip(_BOM))
    elements = [e for e in root.iter() if _local_name(e.tag) == "testcase"]

    statuses: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for case, element in zip(summary.cases, elements):
        statuses.setdefault(case.identifier, []).append(case.status)
        durations.setdefault(case.identifier, [])
        value = _duration(element)
        if value is not None and case.status != SKIPPED:
            durations[case.identifier].append(value)

    outcomes: dict[str, tuple[str, tuple[float, ...]]] = {}
    for identifier, case_statuses in statuses.items():
        if FAILED in case_statuses:
            status = FAILED
        elif PASSED in case_statuses:
            status = PASSED
        else:
            status = SKIPPED
        outcomes[identifier] = (status, tuple(durations[identifier]))
    return outcomes


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile, or ``0.0`` for no samples."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-_P95_PERCENT * len(ordered) // 100)  # ceil(0.95 * n)
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str:
    """Classify the non-skipped run statuses of one test, oldest first.

    ``statuses`` must be non-empty and contain only PASSED or FAILED.
    """
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    if failed == 0:
        return STABLE_PASS
    if passed == 0:
        return STABLE_FAIL
    if (
        len(statuses) >= 2
        and statuses[-1] == FAILED
        and all(status == PASSED for status in statuses[:-1])
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _flakiness(statuses: Sequence[str]) -> Fraction:
    """Return the share of adjacent observed runs whose outcome changed."""
    if len(statuses) < 2:
        return Fraction(0)
    changes = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    return Fraction(changes, len(statuses) - 1)


def analyze_runs(run_xml_texts: Sequence[str]) -> FlakinessReport:
    """Classify every test seen across ordered JUnit XML runs.

    Args:
        run_xml_texts: one JUnit XML document per CI run, oldest first.

    Raises:
        TypeError: if ``run_xml_texts`` is a ``str`` or not a sequence of
            strings, or if an element is not a string.
        ValueError: if no runs are given, or a run is malformed or contains a
            DOCTYPE declaration, or a ``time`` attribute is invalid.
    """
    if isinstance(run_xml_texts, (str, bytes)) or not isinstance(
        run_xml_texts, Sequence
    ):
        raise TypeError("run_xml_texts must be a sequence of XML strings")
    if len(run_xml_texts) == 0:
        raise ValueError("at least one JUnit XML run is required")

    statuses: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for index, xml_text in enumerate(run_xml_texts):
        if not isinstance(xml_text, str):
            raise TypeError(f"run {index} must be a str")
        try:
            outcomes = _run_outcomes(xml_text)
        except ValueError as exc:
            raise ValueError(f"run {index}: {exc}") from None
        for identifier, (status, run_durations) in outcomes.items():
            durations.setdefault(identifier, []).extend(run_durations)
            if status != SKIPPED:
                statuses.setdefault(identifier, []).append(status)

    tests: list[TestFlakiness] = []
    for identifier, observed in statuses.items():
        passed = observed.count(PASSED)
        failed = observed.count(FAILED)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(observed),
                observed_runs=len(observed),
                passed_runs=passed,
                failed_runs=failed,
                pass_rate=Fraction(passed, len(observed)),
                flakiness=_flakiness(observed),
                p95_duration=_p95(durations[identifier]),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness, -t.failed_runs, t.identifier))
    return FlakinessReport(run_count=len(run_xml_texts), tests=tuple(tests))


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serialisable dict; fractions are exact ``"n/d"`` strings."""
    return {
        "run_count": report.run_count,
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "observed_runs": test.observed_runs,
                "passed_runs": test.passed_runs,
                "failed_runs": test.failed_runs,
                "pass_rate": str(test.pass_rate),
                "flakiness": str(test.flakiness),
                "p95_duration": test.p95_duration,
            }
            for test in report.tests
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Serialise a report as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render the ranked triage table as Markdown."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Runs | Failed | Pass rate | "
        "Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            "| {rank} | {test} | {cls} | {runs} | {failed} | {rate} | "
            "{flaky} | {p95:.6f} |".format(
                rank=rank,
                test=_cell(test.identifier),
                cls=test.classification,
                runs=test.observed_runs,
                failed=test.failed_runs,
                rate=test.pass_rate,
                flaky=test.flakiness,
                p95=test.p95_duration,
            )
        )
    return "\n".join(lines) + "\n"
