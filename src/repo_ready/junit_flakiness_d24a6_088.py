"""Aggregate JUnit XML across ordered CI runs and classify flaky tests.

``analyze_junit_runs`` takes the JUnit XML reports of several CI runs, ordered
from oldest to newest, and classifies every test that was executed at least
once:

- ``stable_pass``: executed and passed in every executed run;
- ``stable_fail``: executed and failed in every executed run;
- ``newly_regressed``: passed in every executed run before the newest one,
  and failed in the newest one;
- ``flaky``: any other mix of passes and failures.

Skipped outcomes never count as passes or failures: they are left out of the
pass rate, the classification and the duration percentile.  A test that was
only ever skipped is not reported.

XML is parsed with :mod:`xml.etree.ElementTree`.  Documents carrying a
``<!DOCTYPE>`` declaration (and therefore any entity definitions) are rejected
before parsing, so entities are never defined or expanded.

Output is deterministic: tests are ranked by flakiness, then failure count,
then identifier, and :func:`to_json` sorts its keys.
"""

from __future__ import annotations

import dataclasses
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
# A DOCTYPE may only appear in the prolog: after an optional XML declaration,
# comments, processing instructions and whitespace.
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)
_P95 = 0.95


@dataclass(frozen=True)
class TestFlakiness:
    """Cross-run statistics and classification for one test.

    ``runs`` counts the executed (passed or failed) runs only.  ``transitions``
    counts pass/fail changes between consecutive executed runs, and
    ``flakiness`` is ``transitions / (runs - 1)`` (0.0 for a single run).
    ``duration_p95`` is the nearest-rank 95th percentile of the durations of
    the executed runs, in seconds.
    """

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    duration_p95: float
    transitions: int
    flakiness: float


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_junit_runs`, tests ranked most flaky first."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestFlakiness, ...]

    def to_dict(self) -> dict:
        """Return a plain dict with the tests in ranked order."""
        return {
            "run_count": self.run_count,
            "tests": [dataclasses.asdict(test) for test in self.tests],
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _identifier(testcase: ET.Element) -> str:
    """Return ``classname.name`` (or the non-empty part) for a testcase."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    return ".".join(part for part in (classname, name) if part) or "<unnamed>"


def _duration(value: str | None) -> float:
    """Return the ``time`` attribute as seconds; missing or blank means 0.0."""
    if value is None or not value.strip():
        return 0.0
    try:
        seconds = float(value)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid testcase time attribute")
    return seconds


def _status(testcase: ET.Element) -> str:
    """Return the outcome of one ``<testcase>`` element."""
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return _FAILED
    if child_tags & _SKIPPED_TAGS:
        return _SKIPPED
    return _PASSED


# When a test appears more than once in the same report, the strongest
# outcome wins: a failure beats a pass, and a pass beats a skip.
_RANK = {_SKIPPED: 0, _PASSED: 1, _FAILED: 2}


def _parse_run(xml_text: str) -> dict[str, tuple[str, float]]:
    """Map each test identifier in one report to ``(status, duration)``."""
    if not isinstance(xml_text, str):
        raise TypeError("each run must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return {}
    if _DOCTYPE_RE.match(text):
        raise ValueError("JUnit XML with a DOCTYPE declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    outcomes: dict[str, tuple[str, float]] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        identifier = _identifier(element)
        status = _status(element)
        duration = _duration(element.get("time"))
        previous = outcomes.get(identifier)
        if previous is None or _RANK[status] >= _RANK[previous[0]]:
            outcomes[identifier] = (status, duration)
    return outcomes


def _p95(durations: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile of non-empty ``durations``."""
    ordered = sorted(durations)
    index = max(0, math.ceil(_P95 * len(ordered)) - 1)
    return round(ordered[index], 6)


def _classify(executed: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed outcomes, oldest first."""
    if _FAILED not in executed:
        return STABLE_PASS
    if _PASSED not in executed:
        return STABLE_FAIL
    if executed[-1] == _FAILED and all(status == _PASSED for status in executed[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def _build_test(identifier: str, entries: Sequence[tuple[str, float]]) -> TestFlakiness | None:
    """Summarize one test across runs, or return ``None`` if never executed."""
    executed = [(status, duration) for status, duration in entries if status != _SKIPPED]
    if not executed:
        return None
    statuses = [status for status, _ in executed]
    runs = len(statuses)
    passed = statuses.count(_PASSED)
    transitions = sum(1 for before, after in zip(statuses, statuses[1:]) if before != after)
    flakiness = round(transitions / (runs - 1), 4) if runs > 1 else 0.0
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(statuses),
        runs=runs,
        passed=passed,
        failed=runs - passed,
        skipped=len(entries) - runs,
        pass_rate=round(passed / runs, 4),
        duration_p95=_p95([duration for _, duration in executed]),
        transitions=transitions,
        flakiness=flakiness,
    )


def analyze_junit_runs(runs: Sequence[str]) -> FlakinessReport:
    """Aggregate JUnit XML reports from ordered CI runs and classify tests.

    ``runs`` holds one JUnit XML document per CI run, oldest first.  An empty
    document or one without ``<testcase>`` elements contributes no outcomes.

    Raises:
        TypeError: if ``runs`` is not a sequence of strings.
        ValueError: if ``runs`` is empty, a document declares a DOCTYPE or is
            not well-formed, or a ``time`` attribute is not a finite,
            non-negative number.  Messages never include document content.
    """
    if isinstance(runs, str) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML strings")
    if not runs:
        raise ValueError("at least one run is required")

    history: dict[str, list[tuple[str, float]]] = {}
    for xml_text in runs:
        for identifier, outcome in _parse_run(xml_text).items():
            history.setdefault(identifier, []).append(outcome)

    built = [
        test
        for identifier, entries in history.items()
        if (test := _build_test(identifier, entries)) is not None
    ]
    built.sort(key=lambda test: (-test.flakiness, -test.failed, test.identifier))
    return FlakinessReport(run_count=len(runs), tests=tuple(built))


def to_json(report: FlakinessReport) -> str:
    """Render ``report`` as JSON with sorted keys and a trailing newline."""
    return json.dumps(report.to_dict(), sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    """Escape a value for use inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table, most flaky first."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
    ]
    if not report.tests:
        lines.append("_No executed tests found._")
        return "\n".join(lines) + "\n"

    lines += [
        "| Rank | Test | Classification | Runs | Passed | Failed | Skipped "
        "| Pass rate | p95 (s) | Transitions | Flakiness |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_cell(test.identifier)} | {test.classification} "
            f"| {test.runs} | {test.passed} | {test.failed} | {test.skipped} "
            f"| {test.pass_rate:.4f} | {test.duration_p95:.6f} "
            f"| {test.transitions} | {test.flakiness:.4f} |"
        )
    return "\n".join(lines) + "\n"
