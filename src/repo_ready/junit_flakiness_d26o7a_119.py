"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

:func:`parse_junit_run` turns one JUnit XML ``<testsuites>`` (or bare
``<testsuite>``) document into a :class:`JUnitRun`.  Documents containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before parsing
(fail-closed), so no entity is ever defined or expanded.

:func:`classify_runs` aggregates ordered CI runs (oldest first) and assigns
each test one of:

``stable_pass``
    every execution passed;
``stable_fail``
    every execution failed;
``newly_regressed``
    the executions are some passes followed by failures, with no recovery
    (exactly one pass-to-fail transition, starting from a pass);
``flaky``
    any other mix of passing and failing executions.

Skipped executions do not count towards pass rates.  A test that was only
ever skipped is listed in ``unclassified`` rather than given a class.

:func:`to_json` and :func:`to_markdown` render a :class:`FlakinessReport`
deterministically: tests are ranked by flakiness (descending), then failure
count (descending), then identifier (ascending).
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_P95 = 0.95


@dataclass(frozen=True)
class TestResult:
    """One test's outcome within a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    outcome: str
    duration: float = 0.0


@dataclass(frozen=True)
class JUnitRun:
    """All test outcomes from one CI run, one entry per identifier."""

    run_id: str
    results: tuple[TestResult, ...] = ()


@dataclass(frozen=True)
class TestClassification:
    """Aggregated history of one test across the ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classifications plus the runs they were computed from."""

    runs: tuple[str, ...]
    tests: tuple[TestClassification, ...]
    unclassified: tuple[str, ...] = field(default=())

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, including zero counts."""
        return {
            name: sum(1 for test in self.tests if test.classification == name)
            for name in CLASSIFICATIONS
        }


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, identifier: str) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time for test {identifier!r}")
    return value


def _case_result(testcase: ET.Element) -> TestResult:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif child_tags & _SKIPPED_TAGS:
        outcome = SKIPPED
    else:
        outcome = PASSED
    duration = _parse_duration(testcase.get("time"), identifier)
    return TestResult(identifier=identifier, outcome=outcome, duration=duration)


_OUTCOME_PRECEDENCE = {FAILED: 2, PASSED: 1, SKIPPED: 0}


def _merge(results: Iterable[TestResult]) -> tuple[TestResult, ...]:
    """Collapse repeated identifiers in one run into a single result.

    A run's outcome for an identifier is failed if any case failed, otherwise
    passed if any case passed, otherwise skipped.  Durations are summed.
    """
    merged: dict[str, tuple[str, float]] = {}
    for result in results:
        outcome, duration = merged.get(result.identifier, (SKIPPED, 0.0))
        if _OUTCOME_PRECEDENCE[result.outcome] > _OUTCOME_PRECEDENCE[outcome]:
            outcome = result.outcome
        merged[result.identifier] = (outcome, duration + result.duration)
    return tuple(
        TestResult(identifier=identifier, outcome=outcome, duration=duration)
        for identifier, (outcome, duration) in sorted(merged.items())
    )


def parse_junit_run(run_id: str, xml_text: str) -> JUnitRun:
    """Parse one JUnit XML document into a :class:`JUnitRun`.

    Every ``<testcase>`` at any depth counts; namespaces are ignored.  A case
    with ``<failure>``/``<error>`` is failed, one with ``<skipped>`` is skipped,
    otherwise passed.  An empty suite or empty/whitespace input yields a run
    with no results.

    Raises:
        TypeError: if ``run_id`` or ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, has an unexpected root element, or has an
            invalid ``time`` attribute.  Messages never include document text.
    """
    if not isinstance(run_id, str):
        raise TypeError("run_id must be a str")
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return JUnitRun(run_id=run_id)
    if _FORBIDDEN_DECLARATION_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    if _local_name(root.tag) not in {"testsuites", "testsuite"}:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results = [
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    ]
    return JUnitRun(run_id=run_id, results=_merge(results))


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; ``0.0`` for an empty sequence."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(_P95 * len(ordered))
    return ordered[rank - 1]


def _classify(identifier: str, outcomes: Sequence[TestResult]) -> TestClassification | None:
    executed = [result for result in outcomes if result.outcome != SKIPPED]
    if not executed:
        return None
    passed = sum(1 for result in executed if result.outcome == PASSED)
    failed = len(executed) - passed
    skipped = len(outcomes) - len(executed)

    statuses = [result.outcome for result in executed]
    transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
    if transitions == 0:
        classification = STABLE_PASS if failed == 0 else STABLE_FAIL
    elif statuses[0] == PASSED and transitions == 1:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY
    flakiness = transitions / (len(executed) - 1) if len(executed) > 1 else 0.0
    return TestClassification(
        identifier=identifier,
        classification=classification,
        executed=len(executed),
        passed=passed,
        failed=failed,
        skipped=skipped,
        pass_rate=passed / len(executed),
        flakiness=flakiness,
        duration_p95=_p95([result.duration for result in executed]),
    )


def classify_runs(runs: Sequence[JUnitRun]) -> FlakinessReport:
    """Classify every test seen across ``runs``, which are ordered oldest first.

    A test absent from a run is not executed in that run.  The result is
    independent of the order of results within each run.
    """
    run_ids = tuple(run.run_id for run in runs)
    history: dict[str, list[TestResult]] = {}
    for run in runs:
        for result in run.results:
            history.setdefault(result.identifier, []).append(result)

    classified: list[TestClassification] = []
    unclassified: list[str] = []
    for identifier in sorted(history):
        verdict = _classify(identifier, history[identifier])
        if verdict is None:
            unclassified.append(identifier)
        else:
            classified.append(verdict)

    classified.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(
        runs=run_ids,
        tests=tuple(classified),
        unclassified=tuple(unclassified),
    )


def _test_dict(test: TestClassification) -> dict[str, object]:
    return {
        "identifier": test.identifier,
        "classification": test.classification,
        "executed": test.executed,
        "passed": test.passed,
        "failed": test.failed,
        "skipped": test.skipped,
        "pass_rate": test.pass_rate,
        "flakiness": test.flakiness,
        "duration_p95": test.duration_p95,
    }


def to_json(report: FlakinessReport) -> str:
    """Render ``report`` as JSON with sorted keys and a trailing newline."""
    payload = {
        "runs": list(report.runs),
        "counts": report.counts(),
        "tests": [_test_dict(test) for test in report.tests],
        "unclassified": list(report.unclassified),
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table ranked as in the report."""
    lines = [
        "| Rank | Test | Class | Executed | Passed | Failed | Skipped "
        "| Pass rate | Flakiness | p95 (s) |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            "| {rank} | {name} | {cls} | {executed} | {passed} | {failed} "
            "| {skipped} | {pass_rate:.2%} | {flakiness:.2%} | {p95:.3f} |".format(
                rank=rank,
                name=_cell(test.identifier),
                cls=test.classification,
                executed=test.executed,
                passed=test.passed,
                failed=test.failed,
                skipped=test.skipped,
                pass_rate=test.pass_rate,
                flakiness=test.flakiness,
                p95=test.duration_p95,
            )
        )
    if report.unclassified:
        lines.append("")
        lines.append("Not executed in any run (skipped only): " + ", ".join(
            _cell(name) for name in report.unclassified
        ))
    return "\n".join(lines) + "\n"
