"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``).  Documents are parsed with :mod:`xml.etree.ElementTree`;
any document containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is
rejected before parsing, so no entity is ever defined or expanded.  Malformed
documents raise :class:`JUnitParseError` instead of being partially read.

Runs are given oldest first.  Per run a test is ``passed``, ``failed``
(``<failure>`` or ``<error>``), ``skipped`` or absent; skipped and absent runs
do not count as executions.  Using only the executed outcomes, in run order:

* ``stable_pass`` -- every execution passed;
* ``stable_fail`` -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition ending in the latest execution;
* ``flaky`` -- any other mix of passes and failures.

Tests that were never executed are listed separately as ``skipped_tests``.
Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method, so results never depend on float rounding.
Reports are ranked by flakiness (pass/fail transitions per possible
transition), then failure count, then test identifier.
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

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_HISTORY_CODES = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
# Within one run a failing case outranks a passing one, which outranks a skip.
_OUTCOME_PRIORITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """Raised when a JUnit XML document is malformed or unsupported."""


class JUnitSecurityError(JUnitParseError):
    """Raised when a document declares a DOCTYPE or ENTITY."""


@dataclass(frozen=True)
class TestCaseResult:
    """One ``<testcase>`` element from a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str | None, ...]
    passes: int
    failures: int
    flakiness: Fraction
    pass_rate: Fraction
    duration_p95: float

    @property
    def executions(self) -> int:
        return self.passes + self.failures

    @property
    def history_code(self) -> str:
        return "".join(_HISTORY_CODES[outcome] for outcome in self.history)


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked flakiness results for a sequence of runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_tests: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> list[TestCaseResult]:
    """Parse one JUnit XML document into its test case results.

    Raises :class:`JUnitSecurityError` for DOCTYPE/ENTITY declarations and
    :class:`JUnitParseError` for any other malformed input.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(document):
        raise JUnitSecurityError("DOCTYPE/ENTITY declarations are not allowed")
    # ElementTree rejects str input that carries an encoding declaration.
    try:
        root = ET.fromstring(document.encode("utf-8"))
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from None
    if root.tag not in _ROOT_TAGS:
        raise JUnitParseError(f"unexpected JUnit root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestCaseResult:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitParseError("<testcase> is missing a name")
    classname = case.get("classname", "").strip()
    identifier = f"{classname}.{name}" if classname else name

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED

    raw_time = case.get("time", "0")
    try:
        duration = float(raw_time)
    except ValueError:
        raise JUnitParseError(
            f"invalid time {raw_time!r} for {identifier}"
        ) from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitParseError(f"invalid time {raw_time!r} for {identifier}")
    return TestCaseResult(identifier, outcome, duration)


def analyze_documents(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Parse JUnit XML documents (oldest run first) and classify the tests."""
    return analyze_runs([parse_junit_xml(document) for document in documents])


def analyze_runs(runs: Sequence[Iterable[TestCaseResult]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report."""
    histories: dict[str, list[str | None]] = {}
    durations: dict[str, list[float]] = {}
    for index, run in enumerate(runs):
        for case in run:
            history = histories.setdefault(case.identifier, [None] * len(runs))
            current = history[index]
            if (
                current is None
                or _OUTCOME_PRIORITY[case.outcome] > _OUTCOME_PRIORITY[current]
            ):
                history[index] = case.outcome
            if case.outcome != SKIPPED:
                durations.setdefault(case.identifier, []).append(case.duration)

    tests = []
    skipped_tests = []
    for identifier, history in histories.items():
        executed = [outcome for outcome in history if outcome in (PASSED, FAILED)]
        if not executed:
            skipped_tests.append(identifier)
            continue
        passes = executed.count(PASSED)
        transitions = sum(
            1 for before, after in zip(executed, executed[1:]) if before != after
        )
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(executed, transitions),
                history=tuple(history),
                passes=passes,
                failures=len(executed) - passes,
                flakiness=(
                    Fraction(transitions, len(executed) - 1)
                    if len(executed) > 1
                    else Fraction(0)
                ),
                pass_rate=Fraction(passes, len(executed)),
                duration_p95=_p95(durations[identifier]),
            )
        )
    tests.sort(key=lambda test: (-test.flakiness, -test.failures, test.identifier))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        skipped_tests=tuple(sorted(skipped_tests)),
    )


def _classify(executed: list[str], transitions: int) -> str:
    if transitions == 0:
        return STABLE_PASS if executed[0] == PASSED else STABLE_FAIL
    if transitions == 1 and executed[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty list."""
    ordered = sorted(values)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[rank - 1]


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serializable view of ``report`` in ranked order."""
    counts = {
        name: 0 for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
    }
    for test in report.tests:
        counts[test.classification] += 1
    return {
        "run_count": report.run_count,
        "summary": counts,
        "skipped_tests": list(report.skipped_tests),
        "tests": [
            {
                "rank": rank,
                "identifier": test.identifier,
                "classification": test.classification,
                "history": test.history_code,
                "executions": test.executions,
                "passes": test.passes,
                "failures": test.failures,
                "pass_rate": _fraction_text(test.pass_rate),
                "flakiness": _fraction_text(test.flakiness),
                "duration_p95": test.duration_p95,
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic JSON with sorted keys."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table in ranked order."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
    ]
    if report.tests:
        lines += [
            "| Rank | Test | Classification | Pass rate | Failures"
            " | Flakiness | p95 (s) | History |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for rank, test in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | `{_escape_cell(test.identifier)}`"
                f" | {test.classification}"
                f" | {_fraction_text(test.pass_rate)}"
                f" ({float(test.pass_rate):.2%})"
                f" | {test.failures}"
                f" | {_fraction_text(test.flakiness)}"
                f" | {test.duration_p95:.3f}"
                f" | `{test.history_code}` |"
            )
    else:
        lines.append("_No executed tests._")
    if report.skipped_tests:
        lines += ["", "## Never executed", ""]
        lines += [f"- `{_escape_cell(name)}`" for name in report.skipped_tests]
    return "\n".join(lines) + "\n"
