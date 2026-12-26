"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run's report is parsed with :mod:`xml.etree.ElementTree`.  Any document
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration is rejected before
parsing (fail-closed), so no internal or external entities are ever defined
or expanded.

Outcomes are then aggregated per test across the runs, in the order given
(oldest first).  Skipped executions and runs in which a test is absent are
ignored for classification; the remaining pass/fail sequence decides:

* ``stable_pass``     -- every execution passed;
* ``stable_fail``     -- every execution failed;
* ``newly_regressed`` -- one or more passes followed only by failures;
* ``flaky``           -- any other mix of passes and failures.

A test that was never executed (skipped in every run) is labelled
``skipped`` so it still appears in the triage output.

Pass rates are exact :class:`fractions.Fraction` values and the duration p95
uses the nearest-rank method over executed runs that report a ``time``.
JSON and Markdown renderings are deterministic: tests are ranked by
flakiness (pass/fail transitions), then failure count, then identifier.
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
NEVER_RUN = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_DTD_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


@dataclass(frozen=True)
class TestExecution:
    """One test case's outcome in a single run.

    ``duration`` is the ``time`` attribute in seconds, or ``None`` if absent.
    """

    __test__ = False  # not a pytest test class

    test_id: str
    outcome: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    history: tuple[str | None, ...]
    passes: int
    failures: int
    skips: int
    transitions: int
    pass_rate: Fraction | None
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view; the pass rate is ``"p/q"``."""
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "history": list(self.history),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "transitions": self.transitions,
            "pass_rate": None if self.pass_rate is None else _fraction_text(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None, test_id: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        duration = float(raw)
    except ValueError:
        raise ValueError(f"invalid time for test {test_id!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"invalid time for test {test_id!r}")
    return duration


def _execution(testcase: ET.Element) -> TestExecution:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif child_tags & _SKIPPED_TAGS:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return TestExecution(test_id, outcome, _parse_duration(testcase.get("time"), test_id))


def parse_junit_run(xml_text: str) -> tuple[TestExecution, ...]:
    """Parse one run's JUnit XML report into executions in document order.

    The root must be ``<testsuites>`` or ``<testsuite>``; every nested
    ``<testcase>`` is collected.  ``<failure>``/``<error>`` children mean
    failed, ``<skipped>`` means skipped, anything else passed.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: on DOCTYPE/ENTITY declarations, malformed XML, an
            unexpected root element or an invalid ``time`` attribute.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _DTD_RE.search(xml_text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed JUnit XML at line {line}, column {column}") from None
    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be <testsuites> or <testsuite>")
    return tuple(
        _execution(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _merge_run(executions: Sequence[TestExecution]) -> dict[str, TestExecution]:
    """Collapse repeated test ids in one run: worst outcome, longest duration."""
    merged: dict[str, TestExecution] = {}
    for execution in executions:
        previous = merged.get(execution.test_id)
        if previous is None:
            merged[execution.test_id] = execution
            continue
        outcome = max(previous.outcome, execution.outcome, key=_OUTCOME_SEVERITY.__getitem__)
        durations = [d for d in (previous.duration, execution.duration) if d is not None]
        merged[execution.test_id] = TestExecution(
            execution.test_id, outcome, max(durations) if durations else None
        )
    return merged


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for no samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _classify(executed: Sequence[str]) -> str:
    if not executed:
        return NEVER_RUN
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    first_failure = executed.index(FAILED)
    if first_failure > 0 and PASSED not in executed[first_failure:]:
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[Sequence[TestExecution]]) -> list[TestFlakiness]:
    """Aggregate ordered runs (oldest first) into ranked per-test results.

    ``history`` holds each run's outcome for the test, ``None`` when the test
    is absent from that run.  ``pass_rate`` is passes over executed (passed
    or failed) runs, ``None`` if never executed.  ``transitions`` counts
    pass/fail flips between consecutive executions.
    """
    merged_runs = [_merge_run(run) for run in runs]
    test_ids = sorted({test_id for run in merged_runs for test_id in run})

    results = []
    for test_id in test_ids:
        present = [run[test_id] for run in merged_runs if test_id in run]
        executed = [e for e in present if e.outcome != SKIPPED]
        sequence = [e.outcome for e in executed]
        passes = sequence.count(PASSED)
        failures = sequence.count(FAILED)
        results.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(sequence),
                history=tuple(
                    run[test_id].outcome if test_id in run else None for run in merged_runs
                ),
                passes=passes,
                failures=failures,
                skips=len(present) - len(executed),
                transitions=sum(a != b for a, b in zip(sequence, sequence[1:])),
                pass_rate=Fraction(passes, len(sequence)) if sequence else None,
                duration_p95=_p95([e.duration for e in executed if e.duration is not None]),
            )
        )
    results.sort(key=lambda r: (-r.transitions, -r.failures, r.test_id))
    return results


def render_json(results: Sequence[TestFlakiness]) -> str:
    """Render ranked results as deterministic, key-sorted JSON."""
    return json.dumps([r.to_dict() for r in results], indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_markdown(results: Sequence[TestFlakiness]) -> str:
    """Render ranked results as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Transitions | Failures | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, r in enumerate(results, start=1):
        pass_rate = (
            "n/a"
            if r.pass_rate is None
            else f"{_fraction_text(r.pass_rate)} ({float(r.pass_rate) * 100:.2f}%)"
        )
        p95 = "n/a" if r.duration_p95 is None else f"{r.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(r.test_id)} | {r.classification} | {r.transitions} "
            f"| {r.failures} | {pass_rate} | {p95} |"
        )
    return "\n".join(lines) + "\n"
