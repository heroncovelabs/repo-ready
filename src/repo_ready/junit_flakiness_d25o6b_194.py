"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is a JUnit XML document parsed with :mod:`xml.etree.ElementTree`.
Documents containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are
rejected before parsing (fail-closed), so no entity is ever defined or
expanded.  Free text from the reports (failure messages, captured output) is
never read, so secrets printed by tests cannot leak into the triage output.

Per test, the outcomes of the runs (oldest first) are aggregated.  Skipped
runs and runs where the test is absent do not count as executions.  Among the
executed runs:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky`` -- any other mix of passes and failures.

Tests that were never executed are listed separately as unexecuted.  Pass
rates and flip rates are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method over executed runs.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
# When a test id repeats within one run, the most severe outcome wins.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", ABSENT: "-"}


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test case in one run."""

    identifier: str
    outcome: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of this result."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "history": list(self.history),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "pass_rate": float(self.pass_rate),
            "pass_rate_exact": str(self.pass_rate),
            "flip_rate": float(self.flip_rate),
            "flip_rate_exact": str(self.flip_rate),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked per-test results plus the ids of never-executed tests."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    unexecuted: tuple[str, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute; missing or invalid values yield ``None``."""
    if raw is None:
        return None
    try:
        value = float(raw.strip())
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(identifier, outcome, _parse_duration(testcase.get("time")))


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into results keyed by test identifier.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected.  Empty input or an empty suite yields ``{}``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is malformed, or has an unexpected root.  Messages never include
            document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if not xml_text.strip():
        return {}
    if _FORBIDDEN_DECLARATION_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")

    results: dict[str, CaseResult] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        case = _case_result(element)
        previous = results.get(case.identifier)
        if previous is not None and _SEVERITY[previous.outcome] >= _SEVERITY[case.outcome]:
            continue
        results[case.identifier] = case
    return results


def _p95(durations: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` if empty."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes, oldest first."""
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if all(outcome == FAILED for outcome in executed[first_failure:]):
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(identifier: str, cases: Sequence[CaseResult | None]) -> TestFlakiness | None:
    """Aggregate one test's per-run results; ``None`` if never executed."""
    history = tuple(ABSENT if case is None else case.outcome for case in cases)
    executed_cases = [case for case in cases if case is not None and case.outcome != SKIPPED]
    if not executed_cases:
        return None
    executed = [case.outcome for case in executed_cases]
    passes = executed.count(PASSED)
    flips = sum(1 for before, after in zip(executed, executed[1:]) if before != after)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed),
        history=history,
        passes=passes,
        failures=len(executed) - passes,
        skips=history.count(SKIPPED),
        pass_rate=Fraction(passes, len(executed)),
        flip_rate=Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0),
        duration_p95=_p95([case.duration for case in executed_cases if case.duration is not None]),
    )


def classify_runs(runs: Iterable[str]) -> FlakinessReport:
    """Parse ordered JUnit XML runs (oldest first) and classify every test.

    Tests are ranked by flip rate, then failure count (both descending), then
    identifier, so the output is deterministic.
    """
    parsed = [parse_junit_run(text) for text in runs]
    identifiers = sorted({identifier for run in parsed for identifier in run})
    tests: list[TestFlakiness] = []
    unexecuted: list[str] = []
    for identifier in identifiers:
        result = _aggregate(identifier, [run.get(identifier) for run in parsed])
        if result is None:
            unexecuted.append(identifier)
        else:
            tests.append(result)
    tests.sort(key=lambda test: (-test.flip_rate, -test.failures, test.identifier))
    return FlakinessReport(run_count=len(parsed), tests=tuple(tests), unexecuted=tuple(unexecuted))


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "tests": [test.to_dict() for test in report.tests],
        "unexecuted": list(report.unexecuted),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table.

    The history column uses ``P``/``F``/``S``/``-`` for passed, failed,
    skipped and absent, oldest run first.
    """
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Flip rate | Failures | History | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        history = "".join(_HISTORY_SYMBOLS[outcome] for outcome in test.history)
        p95 = "n/a" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_escape_cell(test.identifier)} | {test.classification} "
            f"| {float(test.pass_rate):.2%} | {float(test.flip_rate):.2%} "
            f"| {test.failures} | `{history}` | {p95} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.unexecuted:
        never_run = ", ".join(_escape_cell(identifier) for identifier in report.unexecuted)
        lines.extend(["", f"Never executed: {never_run}"])
    return "\n".join(lines) + "\n"
