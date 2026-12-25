"""Aggregate JUnit XML from ordered CI runs and classify flaky tests.

``classify_runs`` takes the JUnit XML of several CI runs, oldest first, and
classifies every test seen in any run as one of:

- ``stable_pass``: never failed in an executed run (including tests that were
  only ever skipped);
- ``stable_fail``: failed in every executed run;
- ``newly_regressed``: passed in every executed run before the last one, and
  failed in the most recent executed run (a single pass-to-fail transition);
- ``flaky``: any other mix of passing and failing executed runs.

Skipped outcomes are excluded from pass rates, flakiness and duration
statistics.  The pass rate is ``passed / executed`` rounded to four decimals.
The flakiness score is ``transitions / (executed - 1)`` rounded to four
decimals, where a transition is a change of status between consecutive
executed runs.  ``duration_p95`` is the nearest-rank 95th percentile of the
executed durations in seconds.

XML is parsed with :mod:`xml.etree.ElementTree`.  Any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before parsing, so no
entities are defined or expanded.  Error messages never include document
content.

Reports are rendered deterministically: JSON with sorted keys, and Markdown
tables ranked by flakiness score, then failure count, then identifier.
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

_PASSED = "passed"
_FAILED = "failed"
_SKIPPED = "skipped"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_UNSAFE_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class RunOutcome:
    """The outcome and duration of one test case within one CI run."""

    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Classification and statistics for one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    executed_runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float | None
    duration_p95: float
    flakiness_score: float

    def to_dict(self) -> dict[str, object]:
        """Return the entry as a plain dictionary."""
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "executed_runs": self.executed_runs,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": self.pass_rate,
            "duration_p95": self.duration_p95,
            "flakiness_score": self.flakiness_score,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests for a sequence of CI runs, ranked for triage."""

    __test__ = False  # not a pytest test class

    runs: int
    tests: tuple[TestFlakiness, ...]

    def to_dict(self) -> dict[str, object]:
        """Return the report as a plain dictionary."""
        return {"runs": self.runs, "tests": [test.to_dict() for test in self.tests]}

    def to_json(self) -> str:
        """Return the report as JSON with sorted keys."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    def to_markdown(self) -> str:
        """Return a Markdown triage table ranked by flakiness and failures."""
        lines = [
            "| Rank | Test | Classification | Executed | Passed | Failed | "
            "Skipped | Pass rate | p95 (s) | Flakiness |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rank, test in enumerate(self.tests, start=1):
            rate = "n/a" if test.pass_rate is None else f"{test.pass_rate:.4f}"
            identifier = test.identifier.replace("|", "\\|")
            lines.append(
                f"| {rank} | {identifier} | {test.classification} "
                f"| {test.executed_runs} | {test.passed} | {test.failed} "
                f"| {test.skipped} | {rate} | {test.duration_p95:.3f} "
                f"| {test.flakiness_score:.4f} |"
            )
        return "\n".join(lines) + "\n"


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _identifier(testcase: ET.Element) -> str:
    """Return ``classname.name`` for a ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    return ".".join(part for part in (classname, name) if part) or "<unnamed>"


def _duration(testcase: ET.Element) -> float:
    """Return the ``time`` attribute of a ``<testcase>`` in seconds."""
    value = (testcase.get("time") or "").strip()
    if not value:
        return 0.0
    try:
        seconds = float(value)
    except ValueError:
        raise ValueError("JUnit testcase time must be a number") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("JUnit testcase time must be a finite, non-negative number")
    return seconds


def _merge(first: RunOutcome, second: RunOutcome) -> RunOutcome:
    """Combine two cases that share an identifier within one run."""
    for status in (_FAILED, _PASSED):
        if status in (first.status, second.status):
            break
    else:
        status = _SKIPPED
    return RunOutcome(status=status, duration=first.duration + second.duration)


def parse_run(xml_text: str) -> dict[str, RunOutcome]:
    """Parse one JUnit XML report into outcomes keyed by test identifier.

    A ``<failure>`` or ``<error>`` child makes a case failed, a ``<skipped>``
    child makes it skipped, and any other case passed.  Repeated identifiers
    within one report are merged: failed wins over passed, which wins over
    skipped, and durations are summed.  Empty or whitespace-only input yields
    an empty mapping.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document declares a DOCTYPE or ENTITY, is not
            well-formed XML, or has a non-numeric or negative ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return {}
    if _UNSAFE_DECL_RE.search(text):
        raise ValueError("JUnit XML with a DOCTYPE or ENTITY declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    outcomes: dict[str, RunOutcome] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        child_tags = {_local_name(child.tag) for child in element}
        if child_tags & _FAILURE_TAGS:
            status = _FAILED
        elif child_tags & _SKIPPED_TAGS:
            status = _SKIPPED
        else:
            status = _PASSED
        outcome = RunOutcome(status=status, duration=_duration(element))
        identifier = _identifier(element)
        previous = outcomes.get(identifier)
        outcomes[identifier] = outcome if previous is None else _merge(previous, outcome)
    return outcomes


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile, or 0.0 for no durations."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in integer arithmetic
    return ordered[rank - 1]


def _classify(identifier: str, outcomes: Sequence[RunOutcome]) -> TestFlakiness:
    """Classify one test from its outcomes in run order."""
    executed = [outcome for outcome in outcomes if outcome.status != _SKIPPED]
    statuses = [outcome.status for outcome in executed]
    passed = statuses.count(_PASSED)
    failed = statuses.count(_FAILED)
    transitions = sum(1 for before, after in zip(statuses, statuses[1:]) if before != after)

    if failed == 0:
        classification = STABLE_PASS
    elif passed == 0:
        classification = STABLE_FAIL
    elif transitions == 1 and statuses[-1] == _FAILED:
        classification = NEWLY_REGRESSED
    else:
        classification = FLAKY

    count = len(executed)
    return TestFlakiness(
        identifier=identifier,
        classification=classification,
        executed_runs=count,
        passed=passed,
        failed=failed,
        skipped=len(outcomes) - count,
        pass_rate=round(passed / count, 4) if count else None,
        duration_p95=_p95([outcome.duration for outcome in executed]),
        flakiness_score=round(transitions / (count - 1), 4) if count > 1 else 0.0,
    )


def classify_runs(runs: Sequence[str]) -> FlakinessReport:
    """Classify tests across ordered JUnit XML runs, oldest first.

    A test is only considered in the runs whose report contains it.  The
    returned tests are ranked by descending flakiness score, then descending
    failure count, then identifier.  An empty sequence yields an empty report.

    Raises:
        TypeError: if ``runs`` is not a sequence of strings, or an item is
            not a string.
        ValueError: if any run is rejected by :func:`parse_run`.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML strings")
    parsed = [parse_run(run) for run in runs]

    history: dict[str, list[RunOutcome]] = {}
    for run in parsed:
        for identifier, outcome in run.items():
            history.setdefault(identifier, []).append(outcome)

    tests = [_classify(identifier, outcomes) for identifier, outcomes in history.items()]
    tests.sort(key=lambda test: (-test.flakiness_score, -test.failed, test.identifier))
    return FlakinessReport(runs=len(parsed), tests=tuple(tests))
