"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

:func:`parse_junit_run` turns one JUnit XML report into per-case outcomes with
durations.  :func:`classify_runs` aggregates an ordered list of CI runs (oldest
first) and classifies every test that was executed at least once as:

* ``stable_pass``  - every executed run passed;
* ``stable_fail``  - every executed run failed;
* ``newly_regressed`` - the test passed in every earlier executed run and
  failed in the latest one (at least one earlier pass is required);
* ``flaky``        - any other mix of passes and failures.

Skipped runs are not executions: they are excluded from the pass rate, the
transition count and the classification, and a test skipped in every run is
left out of the result.

JUnit XML is parsed with :mod:`xml.etree.ElementTree`.  Documents with a
``<!DOCTYPE>`` declaration are rejected before parsing (fail-closed), so no
entities are defined or expanded.  Failure messages and output are dropped.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import asdict, dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)


@dataclass(frozen=True)
class CaseRun:
    """One test case observed in one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestClassification:
    """Aggregate history and classification of one test across runs.

    ``outcomes`` lists the executed (passed/failed) outcomes oldest first.
    ``pass_rate`` is ``passed_runs / executed_runs``.  ``flip_count`` is the
    number of changes between consecutive executed outcomes.
    ``duration_p95`` is the nearest-rank 95th percentile of the durations of
    the executed runs, in seconds.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    outcomes: tuple[str, ...]
    executed_runs: int
    passed_runs: int
    failed_runs: int
    pass_rate: float
    flip_count: int
    duration_p95: float


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_duration(testcase: ET.Element) -> float:
    """Return the ``time`` attribute of a testcase in seconds (0.0 if absent)."""
    raw = testcase.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time attribute is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be a finite, non-negative number")
    return value


def _case_run(testcase: ET.Element) -> CaseRun:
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
    return CaseRun(identifier=identifier, status=status, duration=_case_duration(testcase))


def parse_junit_run(xml_text: str) -> tuple[CaseRun, ...]:
    """Parse one JUnit XML report into its test case outcomes, in report order.

    Every ``<testcase>`` element is counted regardless of nesting; XML
    namespaces are ignored.  A case with a ``<failure>`` or ``<error>`` child
    is ``failed``, one with a ``<skipped>`` child is ``skipped``, and any other
    case is ``passed``.  The identifier is ``classname.name`` (``<unnamed>``
    when both are missing).  A missing ``time`` attribute counts as 0.0.

    Empty or whitespace-only input yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE, is not well-formed, or
            has a ``time`` attribute that is not a finite non-negative number.
            Messages never include document content.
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
        _case_run(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _duration_p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for an empty sequence."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes (oldest first)."""
    if all(outcome == PASSED for outcome in outcomes):
        return STABLE_PASS
    if all(outcome == FAILED for outcome in outcomes):
        return STABLE_FAIL
    earlier = outcomes[:-1]
    if (
        outcomes[-1] == FAILED
        and earlier
        and all(outcome == PASSED for outcome in earlier)
    ):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(
    xml_reports: Sequence[str],
) -> tuple[TestClassification, ...]:
    """Aggregate ordered JUnit XML reports and classify every executed test.

    ``xml_reports`` lists one JUnit XML document per CI run, oldest first.
    Skipped cases are not executions and are ignored; a test that was only
    ever skipped is omitted.  Results are sorted by identifier.

    Raises:
        TypeError: if ``xml_reports`` is a string or not a sequence of strings.
        ValueError: if ``xml_reports`` is empty, or any report is rejected by
            :func:`parse_junit_run`.
    """
    if isinstance(xml_reports, (str, bytes)) or not isinstance(xml_reports, Sequence):
        raise TypeError("xml_reports must be a sequence of JUnit XML strings")
    if len(xml_reports) == 0:
        raise ValueError("xml_reports must contain at least one run")
    for report in xml_reports:
        if not isinstance(report, str):
            raise TypeError("every entry of xml_reports must be a str")

    history: dict[str, list[CaseRun]] = {}
    for report in xml_reports:
        for case in parse_junit_run(report):
            if case.status == SKIPPED:
                continue
            history.setdefault(case.identifier, []).append(case)

    results: list[TestClassification] = []
    for identifier in sorted(history):
        runs = history[identifier]
        outcomes = tuple(run.status for run in runs)
        executed = len(outcomes)
        passed = outcomes.count(PASSED)
        failed = executed - passed
        flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
        results.append(
            TestClassification(
                identifier=identifier,
                classification=_classify(outcomes),
                outcomes=outcomes,
                executed_runs=executed,
                passed_runs=passed,
                failed_runs=failed,
                pass_rate=passed / executed,
                flip_count=flips,
                duration_p95=_duration_p95([run.duration for run in runs]),
            )
        )
    return tuple(results)


def rank_for_triage(
    classifications: Sequence[TestClassification],
) -> tuple[TestClassification, ...]:
    """Order classifications for triage: most flips, then most failures, then name."""
    return tuple(
        sorted(
            classifications,
            key=lambda item: (-item.flip_count, -item.failed_runs, item.identifier),
        )
    )


def summarize_counts(
    classifications: Sequence[TestClassification],
) -> dict[str, int]:
    """Return how many tests fall into each classification (all keys present)."""
    counts = {name: 0 for name in CLASSIFICATIONS}
    for item in classifications:
        counts[item.classification] += 1
    return counts


def to_json(classifications: Sequence[TestClassification]) -> str:
    """Serialize classifications as deterministic JSON sorted by identifier."""
    payload = {
        "counts": summarize_counts(classifications),
        "tests": [
            asdict(item) | {"outcomes": list(item.outcomes)}
            for item in sorted(classifications, key=lambda item: item.identifier)
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def to_markdown(classifications: Sequence[TestClassification]) -> str:
    """Render a Markdown triage table ranked by :func:`rank_for_triage`."""
    lines = [
        "| Rank | Test | Classification | Runs | Passed | Failed | Pass rate | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, item in enumerate(rank_for_triage(classifications), start=1):
        lines.append(
            f"| {rank} | {item.identifier} | {item.classification} | "
            f"{item.executed_runs} | {item.passed_runs} | {item.failed_runs} | "
            f"{item.pass_rate:.4f} | {item.flip_count} | {item.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
