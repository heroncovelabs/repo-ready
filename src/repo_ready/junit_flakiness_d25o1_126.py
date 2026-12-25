"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each report is parsed with :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing, so no entity is ever defined or expanded (fail-closed).

Per run, a test case resolves to ``passed``, ``failed`` (``<failure>`` or
``<error>``) or ``skipped``.  When a test appears more than once in a run
(e.g. re-runs), a failure wins over a pass, a pass wins over a skip, and the
durations are summed.

Across runs, skipped and absent outcomes are ignored; the executed outcomes,
in run order, give the classification:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passes followed only by failures, i.e. a
  single pass-to-fail transition with the latest executed run failing;
* ``flaky`` -- any other mix of passes and failures.

Tests that never executed (skipped or absent in every run) are not
classified and are listed separately.  Pass rates are exact fractions and
``duration_p95`` uses the nearest-rank method over executed durations.
"""

from __future__ import annotations

import json
import math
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

_STATUS_RANK = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_CHARS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_FAILURE_TAGS = frozenset({"failure", "error"})
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class JUnitFlakinessError(ValueError):
    """Raised when a JUnit report is malformed or unsafe to parse."""


@dataclass(frozen=True)
class RunOutcome:
    """The resolved outcome of one test in one CI run."""

    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history and classification of one test across runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    history: tuple[str | None, ...]
    passed: int
    failed: int
    skipped: int
    transitions: int
    pass_rate: Fraction
    duration_p95: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view of this result."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "history": _history_string(self.history),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "transitions": self.transitions,
            "pass_rate": _format_fraction(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classifications plus the tests that never executed."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]


def parse_junit_run(xml_text: str | bytes) -> dict[str, RunOutcome]:
    """Parse one JUnit XML report into ``{identifier: RunOutcome}``.

    The root may be ``<testsuites>`` or a single ``<testsuite>``.  An empty
    suite yields an empty mapping.
    """
    if isinstance(xml_text, bytes):
        try:
            xml_text = xml_text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitFlakinessError("JUnit report is not valid UTF-8") from exc
    if _FORBIDDEN_DECL_RE.search(xml_text):
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitFlakinessError(f"unexpected JUnit root element <{root.tag}>")

    outcomes: dict[str, RunOutcome] = {}
    for case in root.iter("testcase"):
        identifier = _case_identifier(case)
        current = RunOutcome(_case_status(case), _case_duration(case))
        previous = outcomes.get(identifier)
        if previous is not None:
            status = max(previous.status, current.status, key=_STATUS_RANK.__getitem__)
            current = RunOutcome(status, previous.duration + current.duration)
        outcomes[identifier] = current
    return outcomes


def classify_runs(runs: Sequence[Mapping[str, RunOutcome]]) -> FlakinessReport:
    """Aggregate parsed runs (oldest first) into a ranked report."""
    identifiers = sorted({identifier for run in runs for identifier in run})
    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for identifier in identifiers:
        outcomes = [run.get(identifier) for run in runs]
        result = _classify_test(identifier, outcomes)
        if result is None:
            never_executed.append(identifier)
        else:
            tests.append(result)
    tests.sort(key=lambda t: (-t.transitions, -t.failed, t.identifier))
    return FlakinessReport(len(runs), tuple(tests), tuple(never_executed))


def analyze_junit_runs(xml_reports: Iterable[str | bytes]) -> FlakinessReport:
    """Parse JUnit reports of ordered CI runs (oldest first) and classify them."""
    return classify_runs([parse_junit_run(report) for report in xml_reports])


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "run_count": report.run_count,
        "tests": [test.to_dict() for test in report.tests],
        "never_executed": list(report.never_executed),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table in ranking order."""
    lines = [
        f"## Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | History | Transitions | Failures"
        " | Pass rate | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        percent = float(test.pass_rate) * 100
        lines.append(
            f"| {rank} | {_md_escape(test.identifier)} | {test.classification}"
            f" | `{_history_string(test.history)}` | {test.transitions}"
            f" | {test.failed} | {_format_fraction(test.pass_rate)}"
            f" ({percent:.2f}%) | {test.duration_p95:.3f} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - |")
    if report.never_executed:
        lines += ["", "Never executed:", ""]
        lines += [f"- {_md_escape(name)}" for name in report.never_executed]
    return "\n".join(lines) + "\n"


def _case_identifier(case: ET.Element) -> str:
    name = case.get("name", "")
    classname = case.get("classname", "")
    if not name:
        raise JUnitFlakinessError("testcase without a name attribute")
    return f"{classname}.{name}" if classname else name


def _case_status(case: ET.Element) -> str:
    tags = {child.tag for child in case}
    if tags & _FAILURE_TAGS:
        return FAILED
    if "skipped" in tags:
        return SKIPPED
    return PASSED


def _case_duration(case: ET.Element) -> float:
    raw = case.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError as exc:
        raise JUnitFlakinessError(f"invalid testcase time {raw!r}") from exc
    if not math.isfinite(duration) or duration < 0:
        raise JUnitFlakinessError(f"invalid testcase time {raw!r}")
    return duration


def _classify_test(
    identifier: str, outcomes: Sequence[RunOutcome | None]
) -> TestFlakiness | None:
    history = tuple(outcome.status if outcome else None for outcome in outcomes)
    executed = [o for o in outcomes if o is not None and o.status != SKIPPED]
    if not executed:
        return None
    statuses = [o.status for o in executed]
    passed = statuses.count(PASSED)
    failed = statuses.count(FAILED)
    transitions = sum(a != b for a, b in zip(statuses, statuses[1:]))

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and statuses[-1] == FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    return TestFlakiness(
        identifier=identifier,
        classification=classification,
        history=history,
        passed=passed,
        failed=failed,
        skipped=history.count(SKIPPED),
        transitions=transitions,
        pass_rate=Fraction(passed, len(executed)),
        duration_p95=_nearest_rank_p95([o.duration for o in executed]),
    )


def _nearest_rank_p95(durations: Sequence[float]) -> float:
    ordered = sorted(durations)
    rank = math.ceil(len(ordered) * 95 / 100)
    return ordered[rank - 1]


def _history_string(history: Iterable[str | None]) -> str:
    return "".join(_HISTORY_CHARS[status] for status in history)


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _md_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")
