"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Any document that
mentions a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail closed), so no internal or external entities are ever defined
or expanded.  Malformed XML and invalid ``time`` attributes are rejected too.

Runs are given oldest first.  For every test, the outcomes of the runs in
which it actually executed (skipped and absent runs are ignored) decide its
classification:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures up to
  the latest run (``P P F F``);
* ``flaky`` -- any other mix of passes and failures (``P F P``, ``F P``).

Tests that never executed are listed separately as ``never_executed``.
Pass rates are exact fractions and the duration p95 uses the nearest-rank
method, so it is always one of the observed durations.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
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
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
# When a test appears more than once in one report (e.g. reruns), the worst
# status wins.
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_UNSAFE_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is unsafe or malformed."""


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in a single run."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcomes of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: str
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passes + self.failures


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus the tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into results keyed by test identifier.

    The identifier is ``classname.name`` (or ``name`` without a classname).
    Both ``<testsuites>`` and bare ``<testsuite>`` roots are accepted.
    """
    if _UNSAFE_DECLARATION_RE.search(xml_text):
        raise JUnitParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")

    results: dict[str, CaseResult] = {}
    for case in root.iter("testcase"):
        result = _parse_case(case)
        previous = results.get(result.identifier)
        if previous is not None:
            result = _merge(previous, result)
        results[result.identifier] = result
    return results


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "")
    if not name:
        raise JUnitParseError("testcase without a name")
    classname = case.get("classname", "")
    identifier = f"{classname}.{name}" if classname else name

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(identifier, status, _parse_duration(case.get("time")))


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise JUnitParseError(f"invalid testcase time {raw!r}") from None
    if not duration >= 0.0 or duration == float("inf"):
        raise JUnitParseError(f"invalid testcase time {raw!r}")
    return duration


def _merge(first: CaseResult, second: CaseResult) -> CaseResult:
    status = max(first.status, second.status, key=_STATUS_SEVERITY.__getitem__)
    return CaseResult(first.identifier, status, first.duration + second.duration)


def classify_runs(runs: Sequence[Mapping[str, CaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked flakiness report.

    Tests are ranked by status transitions, then failure count (both
    descending), then identifier.
    """
    identifiers = sorted({identifier for run in runs for identifier in run})
    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier in identifiers:
        results = [run.get(identifier) for run in runs]
        executed = [r for r in results if r is not None and r.status != SKIPPED]
        if not executed:
            never_executed.append(identifier)
            continue
        tests.append(_summarize(identifier, results, executed))

    tests.sort(key=lambda t: (-t.transitions, -t.failures, t.identifier))
    return FlakinessReport(len(runs), tuple(tests), tuple(never_executed))


def _summarize(
    identifier: str,
    results: Sequence[CaseResult | None],
    executed: Sequence[CaseResult],
) -> TestFlakiness:
    statuses = [r.status for r in executed]
    passes = statuses.count(PASSED)
    failures = statuses.count(FAILED)
    history = "".join(
        _HISTORY_CODES[r.status if r is not None else None] for r in results
    )
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(statuses),
        history=history,
        passes=passes,
        failures=failures,
        skips=sum(1 for r in results if r is not None and r.status == SKIPPED),
        transitions=sum(1 for a, b in zip(statuses, statuses[1:]) if a != b),
        pass_rate=Fraction(passes, len(statuses)),
        duration_p95=_p95(r.duration for r in executed),
    )


def _classify(statuses: Sequence[str]) -> str:
    if FAILED not in statuses:
        return STABLE_PASS
    if PASSED not in statuses:
        return STABLE_FAIL
    first_failure = statuses.index(FAILED)
    if first_failure > 0 and PASSED not in statuses[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: Iterable[float]) -> float:
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without float error
    return ordered[rank - 1]


def analyze_junit_runs(xml_texts: Sequence[str]) -> FlakinessReport:
    """Parse JUnit XML reports (oldest first) and classify their tests."""
    return classify_runs([parse_junit_run(text) for text in xml_texts])


def _test_to_dict(test: TestFlakiness) -> dict[str, object]:
    return {
        "classification": test.classification,
        "duration_p95": test.duration_p95,
        "executed": test.executed,
        "failures": test.failures,
        "history": test.history,
        "identifier": test.identifier,
        "pass_rate": f"{test.passes}/{test.executed}",
        "passes": test.passes,
        "skips": test.skips,
        "transitions": test.transitions,
    }


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    counts = {
        name: sum(1 for t in report.tests if t.classification == name)
        for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
    }
    payload = {
        "counts": counts,
        "never_executed": list(report.never_executed),
        "run_count": report.run_count,
        "tests": [_test_to_dict(test) for test in report.tests],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | History | Transitions "
        "| Failures | Pass rate | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        identifier = test.identifier.replace("|", "\\|")
        lines.append(
            f"| {rank} | `{identifier}` | {test.classification} "
            f"| `{test.history}` | {test.transitions} | {test.failures} "
            f"| {test.passes}/{test.executed} ({float(test.pass_rate):.2%}) "
            f"| {test.duration_p95:.3f} |"
        )
    if report.never_executed:
        lines += ["", "Never executed (skipped or absent in every run):", ""]
        lines += [f"- `{identifier}`" for identifier in report.never_executed]
    return "\n".join(lines) + "\n"
