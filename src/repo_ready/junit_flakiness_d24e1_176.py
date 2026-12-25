"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

:func:`parse_junit_run` turns one JUnit XML document into per-test outcomes
(``passed``, ``failed`` or ``skipped``) and durations.  It uses
:mod:`xml.etree.ElementTree` and fails closed: any document containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration, anywhere in the text, is rejected
before parsing so no entity is ever defined or expanded.

:func:`analyze_runs` aggregates runs given oldest first.  Skipped runs and
runs where a test is absent carry no pass/fail evidence and are ignored when
classifying; the remaining *executed* outcomes decide the classification:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: passed, then failed in every executed run since the
  single pass-to-fail transition;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: the test never executed, so it has no pass rate.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs, so results are reproducible.
:func:`render_json` and :func:`render_markdown` emit triage reports ranked by
flip count (outcome changes between consecutive executed runs), then failure
count, then test id.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
NEVER_EXECUTED = "skipped"

_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_FAILURE_TAGS = frozenset({"failure", "error"})
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_HISTORY_SYMBOLS = {PASSED: "P", FAILED: "F", SKIPPED: "S", None: "-"}
_FORBIDDEN_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_NEWLY_REGRESSED_RE = re.compile(r"P+F+")


@dataclass(frozen=True)
class CaseResult:
    """The outcome and duration (seconds, ``None`` if unknown) of one test."""

    test_id: str
    outcome: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs.

    ``history`` holds one entry per run, oldest first: an outcome, or
    ``None`` when the test was absent from that run.
    """

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str | None, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction | None
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view.

        The pass rate is rendered exactly as ``"passes/executed"`` (unreduced).
        """
        executed = self.passes + self.failures
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "history": "".join(_HISTORY_SYMBOLS[outcome] for outcome in self.history),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": f"{self.passes}/{executed}" if executed else None,
            "duration_p95": self.duration_p95,
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute, rejecting non-finite or negative values."""
    if raw is None or not raw.strip():
        return None
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("invalid testcase time attribute")
    return duration


def _case_result(testcase: ET.Element) -> CaseResult:
    """Classify one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, _parse_duration(testcase.get("time")))


def _merge(first: CaseResult, second: CaseResult) -> CaseResult:
    """Combine repeated cases of one run: worst outcome, summed duration."""
    outcome = max(first.outcome, second.outcome, key=_OUTCOME_SEVERITY.__getitem__)
    durations = [d for d in (first.duration, second.duration) if d is not None]
    return CaseResult(first.test_id, outcome, sum(durations) if durations else None)


def parse_junit_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML report into results keyed by test id.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` counts and XML namespaces are ignored.  A test id is
    ``classname.name``.  If a test id repeats within the report, the worst
    outcome wins (failed > passed > skipped) and durations are summed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is empty or malformed, has an unexpected root element, or has an
            invalid ``time`` attribute.  Messages never echo document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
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
        result = _case_result(element)
        previous = results.get(result.test_id)
        results[result.test_id] = result if previous is None else _merge(previous, result)
    return results


def _percentile_95(values: Sequence[float]) -> float | None:
    """Return the nearest-rank 95th percentile, or ``None`` for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in integer arithmetic
    return ordered[rank - 1]


def _classify(executed: Sequence[str]) -> str:
    """Classify a test from its executed (non-skipped) outcomes, oldest first."""
    if not executed:
        return NEVER_EXECUTED
    if all(outcome == PASSED for outcome in executed):
        return STABLE_PASS
    if all(outcome == FAILED for outcome in executed):
        return STABLE_FAIL
    if _NEWLY_REGRESSED_RE.fullmatch("".join(_HISTORY_SYMBOLS[o] for o in executed)):
        return NEWLY_REGRESSED
    return FLAKY


def _aggregate(test_id: str, results: Sequence[CaseResult | None]) -> TestFlakiness:
    """Build the :class:`TestFlakiness` of one test from its per-run results."""
    history = tuple(None if result is None else result.outcome for result in results)
    executed_results = [r for r in results if r is not None and r.outcome != SKIPPED]
    executed = [result.outcome for result in executed_results]
    passes = executed.count(PASSED)
    failures = executed.count(FAILED)
    return TestFlakiness(
        test_id=test_id,
        classification=_classify(executed),
        history=history,
        passes=passes,
        failures=failures,
        skips=history.count(SKIPPED),
        flips=sum(1 for before, after in zip(executed, executed[1:]) if before != after),
        pass_rate=Fraction(passes, len(executed)) if executed else None,
        duration_p95=_percentile_95(
            [r.duration for r in executed_results if r.duration is not None]
        ),
    )


def _rank_key(entry: TestFlakiness) -> tuple[int, int, str]:
    return (-entry.flips, -entry.failures, entry.test_id)


def analyze_runs(xml_runs: Sequence[str]) -> tuple[TestFlakiness, ...]:
    """Aggregate JUnit XML reports of ordered CI runs (oldest first).

    Returns one entry per test id seen in any run, ranked by flips
    (descending), then failures (descending), then test id.  Parsing errors
    from :func:`parse_junit_run` propagate, so one bad report fails the batch.
    """
    if isinstance(xml_runs, str):
        raise TypeError("xml_runs must be a sequence of XML strings, not a str")
    runs = [parse_junit_run(xml_text) for xml_text in xml_runs]
    test_ids = sorted({test_id for run in runs for test_id in run})
    entries = (_aggregate(test_id, [run.get(test_id) for run in runs]) for test_id in test_ids)
    return tuple(sorted(entries, key=_rank_key))


def render_json(entries: Sequence[TestFlakiness]) -> str:
    """Render ranked entries as deterministic, key-sorted JSON."""
    payload = {"tests": [entry.to_dict() for entry in sorted(entries, key=_rank_key)]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _markdown_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(entries: Sequence[TestFlakiness]) -> str:
    """Render ranked entries as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) | History |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for rank, entry in enumerate(sorted(entries, key=_rank_key), start=1):
        data = entry.to_dict()
        pass_rate = (
            "n/a"
            if entry.pass_rate is None
            else f"{data['pass_rate']} ({float(entry.pass_rate) * 100:.1f}%)"
        )
        p95 = "n/a" if entry.duration_p95 is None else f"{entry.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_markdown_cell(entry.test_id)} | {entry.classification} "
            f"| {pass_rate} | {entry.failures} | {entry.flips} | {p95} "
            f"| `{data['history']}` |"
        )
    return "\n".join(lines) + "\n"
