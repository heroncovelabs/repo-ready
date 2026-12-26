"""Aggregate JUnit XML across ordered CI runs and classify flaky tests.

Each CI run is a ``(run_id, junit_xml)`` pair.  Runs are processed in the
order given, so transitions between runs are meaningful.  Every
``<testcase>`` is parsed with :mod:`xml.etree.ElementTree`; a case with a
``<failure>`` or ``<error>`` child is failed, one with a ``<skipped>`` child
is skipped, and any other case passed.  Duplicate identifiers inside one run
are merged with failure taking precedence over pass, and pass over skip.

Documents containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected
fail-closed before parsing, so no entity is ever defined or expanded.

Classification of each test, using only its executed (passed or failed)
outcomes in run order; skipped runs are ignored for the transitions:

* ``stable_pass``: every executed outcome passed.
* ``stable_fail``: every executed outcome failed.
* ``newly_regressed``: the first executed outcome passed, the last failed,
  and the history never flips from failed back to passed (a pass-to-fail
  transition that stayed failing).
* ``flaky``: mixed outcomes that do not match ``newly_regressed``.
* ``skipped_only``: the test was never executed (always skipped).

``pass_rate`` is ``passed / (passed + failed)``.  ``flakiness`` is the number
of adjacent executed outcome changes divided by ``executed - 1`` (0.0 when
fewer than two executed outcomes exist).  ``duration_p95`` uses the
nearest-rank method over the durations of every run in which the test
appeared.  Rendered tables are ranked by flakiness, then failure count, then
identifier, so the output is deterministic.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
SKIPPED_ONLY = "skipped_only"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED, SKIPPED_ONLY)

_PASSED = "passed"
_FAILED = "failed"
_SKIPPED = "skipped"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_UNSAFE_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class CaseResult:
    """One parsed ``<testcase>`` from a single run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestClassification:
    """Aggregated outcomes and classification of one test across all runs."""

    identifier: str
    classification: str
    runs_observed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    flip_count: int
    flakiness: float
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every test seen across the ordered runs."""

    run_ids: tuple[str, ...]
    tests: tuple[TestClassification, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, for every known label."""
        return {
            label: sum(1 for test in self.tests if test.classification == label)
            for label in CLASSIFICATIONS
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(testcase: ET.Element) -> float:
    """Read the ``time`` attribute; missing or empty means 0.0."""
    raw = (testcase.get("time") or "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("testcase time attribute is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("testcase time attribute must be finite and non-negative")
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = _FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = _SKIPPED
    else:
        status = _PASSED
    return CaseResult(identifier, status, _duration(testcase))


def parse_run_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case results, in report order.

    Empty or whitespace-only input yields no results.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has a non-numeric, negative or non-finite
            ``time`` attribute.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _UNSAFE_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(results: Sequence[CaseResult]) -> dict[str, CaseResult]:
    """Merge duplicate identifiers within one run.

    Status precedence is failed over passed over skipped; durations are summed.
    """
    rank = {_FAILED: 2, _PASSED: 1, _SKIPPED: 0}
    merged: dict[str, CaseResult] = {}
    for result in results:
        previous = merged.get(result.identifier)
        if previous is None:
            merged[result.identifier] = result
            continue
        status = max(previous.status, result.status, key=rank.__getitem__)
        merged[result.identifier] = CaseResult(
            result.identifier, status, previous.duration + result.duration
        )
    return merged


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; 0.0 for an empty sequence."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    """Classify a test from its per-run statuses (in run order)."""
    executed = [status for status in outcomes if status != _SKIPPED]
    if not executed:
        return SKIPPED_ONLY
    if all(status == _PASSED for status in executed):
        return STABLE_PASS
    if all(status == _FAILED for status in executed):
        return STABLE_FAIL
    if (
        executed[0] == _PASSED
        and executed[-1] == _FAILED
        and not any(
            before == _FAILED and after == _PASSED
            for before, after in zip(executed, executed[1:])
        )
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _classify_test(identifier: str, runs: Sequence[dict[str, CaseResult]]) -> TestClassification:
    """Build the classification of one identifier from its per-run results."""
    seen = [run[identifier] for run in runs if identifier in run]
    outcomes = [run[identifier].status for run in runs if identifier in run]
    passed = outcomes.count(_PASSED)
    failed = outcomes.count(_FAILED)
    skipped = outcomes.count(_SKIPPED)
    executed = [status for status in outcomes if status != _SKIPPED]
    flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    flakiness = flips / (len(executed) - 1) if len(executed) >= 2 else 0.0
    pass_rate = passed / (passed + failed) if (passed + failed) else None
    return TestClassification(
        identifier=identifier,
        classification=_classify(outcomes),
        runs_observed=len(seen),
        passed=passed,
        failed=failed,
        skipped=skipped,
        pass_rate=pass_rate,
        flip_count=flips,
        flakiness=flakiness,
        duration_p95=_p95([result.duration for result in seen]),
    )


def _validate_runs(runs: object) -> list[tuple[str, str]]:
    """Check the ordered ``(run_id, junit_xml)`` pairs and return them as a list."""
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of (run_id, junit_xml) pairs")
    checked: list[tuple[str, str]] = []
    for item in runs:
        if not isinstance(item, tuple) or len(item) != 2:
            raise TypeError("each run must be a (run_id, junit_xml) tuple")
        run_id, xml_text = item
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if not isinstance(xml_text, str):
            raise TypeError("junit_xml must be a str")
        checked.append((run_id, xml_text))
    ids = [run_id for run_id, _ in checked]
    if len(set(ids)) != len(ids):
        raise ValueError("run_id values must be unique")
    return checked


def _rank_key(test: TestClassification) -> tuple[float, int, str]:
    """Sort key: most flaky first, then most failures, then identifier."""
    return (-test.flakiness, -test.failed, test.identifier)


def analyze_runs(runs: Sequence[tuple[str, str]]) -> FlakinessReport:
    """Aggregate ordered CI runs and classify every test seen in them.

    Args:
        runs: ordered ``(run_id, junit_xml)`` pairs, oldest run first.

    Returns:
        A :class:`FlakinessReport` whose tests are ranked by flakiness,
        then failure count (both descending), then identifier.

    Raises:
        TypeError: if ``runs`` or an element has the wrong type, or a
            ``junit_xml`` value is not a string.
        ValueError: if a run id is empty or repeated, or a run's XML is
            rejected by :func:`parse_run_xml`.
    """
    checked = _validate_runs(runs)
    merged_runs: list[dict[str, CaseResult]] = []
    for _, xml_text in checked:
        merged_runs.append(_merge_run(parse_run_xml(xml_text)))
    identifiers = sorted({ident for run in merged_runs for ident in run})
    tests = sorted(
        (_classify_test(ident, merged_runs) for ident in identifiers),
        key=_rank_key,
    )
    return FlakinessReport(
        run_ids=tuple(run_id for run_id, _ in checked),
        tests=tuple(tests),
    )


def _rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def report_to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic JSON (sorted keys, 2-space indent)."""
    payload = {
        "run_ids": list(report.run_ids),
        "counts": report.counts(),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "runs_observed": test.runs_observed,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": test.pass_rate,
                "flip_count": test.flip_count,
                "flakiness": test.flakiness,
                "duration_p95": test.duration_p95,
            }
            for test in report.tests
        ],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def report_to_markdown(report: FlakinessReport) -> str:
    """Render a triage table ranked by flakiness, then failure count."""
    lines = [
        "| # | Test | Classification | Runs | Pass rate | Flakiness | Failed | Skipped | p95 (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {test.identifier} | {test.classification} | "
            f"{test.runs_observed} | {_rate(test.pass_rate)} | "
            f"{test.flakiness:.4f} | {test.failed} | {test.skipped} | "
            f"{test.duration_p95:.3f} |"
        )
    return "\n".join(lines) + "\n"
