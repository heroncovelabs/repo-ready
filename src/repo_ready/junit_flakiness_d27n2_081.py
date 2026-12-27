"""Aggregate JUnit XML from ordered CI runs and classify test flakiness.

``parse_junit_run`` reads one JUnit XML report with :mod:`xml.etree.ElementTree`.
The parser itself refuses DOCTYPE declarations: the XML parser is given a
``TreeBuilder`` whose ``doctype()`` hook raises.  Entities can only be declared
inside a DOCTYPE, so nothing is ever defined or expanded.  This check runs in
the parser, not on the text, so it also covers UTF-16 documents with or without
a byte order mark, which the parser detects by itself.

``analyze_runs`` takes reports in CI order (oldest first) and classifies every
executed test as:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: passed in one or more earlier runs, then failed in every
  run since the first failure;
- ``flaky``: any other mix of passes and failures.

Skipped runs are not executed and do not count towards pass rates.  Tests that
were only ever skipped are listed separately and not classified.

Pass rates and flakiness are exact :class:`~fractions.Fraction` values.
Flakiness is the share of consecutive executed runs whose outcome changed.
``duration_p95`` is the nearest-rank 95th percentile of the durations of the
executed runs.

Output is deterministic: tests are ranked by flakiness, then failure count,
then identifier, and JSON keys are sorted.  Failure messages and captured output
are dropped, so no test output reaches the report.
"""

from __future__ import annotations

import json
import math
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_STATUS_PRIORITY = {FAILED: 2, PASSED: 1, SKIPPED: 0}


class _NoDoctypeBuilder(ET.TreeBuilder):
    """Tree builder that makes the XML parser reject any DOCTYPE."""

    def doctype(self, name, pubid, system):  # noqa: D102 - parser hook
        raise ValueError("JUnit XML with a DOCTYPE declaration is rejected")


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` element of a single run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across the ordered runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flakiness: Fraction
    duration_p95: float | None

    def to_dict(self) -> dict:
        return {
            "identifier": self.identifier,
            "classification": self.classification,
            "runs": self.runs,
            "executed": self.executed,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "pass_rate": _fraction_text(self.pass_rate),
            "flakiness": _fraction_text(self.flakiness),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Classified tests, ranked, plus the tests that were only skipped."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "run_count": self.run_count,
            "tests": [test.to_dict() for test in self.tests],
            "skipped_only": list(self.skipped_only),
        }

    def to_json(self) -> str:
        """Return the report as JSON with sorted keys."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """Return a triage table ranked by flakiness, then failure count."""
        lines = [
            "# Flaky test triage",
            "",
            f"Runs analysed: {self.run_count}",
            "",
        ]
        if not self.tests:
            lines.append("No executed tests found.")
        else:
            lines += [
                "| Rank | Test | Classification | Runs | Pass rate | Failed "
                "| Flakiness | p95 (s) |",
                "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
            for rank, test in enumerate(self.tests, start=1):
                p95 = "-" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
                lines.append(
                    f"| {rank} | {_md_cell(test.identifier)} | {test.classification}"
                    f" | {test.runs} | {_percent(test.pass_rate)}"
                    f" ({_fraction_text(test.pass_rate)}) | {test.failed}"
                    f" | {_percent(test.flakiness)} | {p95} |"
                )
        if self.skipped_only:
            lines += ["", "Skipped in every run (not classified):", ""]
            lines += [f"- {_md_cell(name)}" for name in self.skipped_only]
        return "\n".join(lines) + "\n"


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _percent(value: Fraction) -> str:
    return f"{float(value) * 100:.2f}%"


def _md_cell(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _case_status(testcase: ET.Element) -> str:
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def _case_duration(testcase: ET.Element) -> float:
    raw = testcase.get("time")
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid time attribute in JUnit XML") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid time attribute in JUnit XML")
    return value


def _parse_root(report: str | bytes) -> ET.Element | None:
    if isinstance(report, str):
        if not report.strip():
            return None
    elif isinstance(report, (bytes, bytearray)):
        if not bytes(report).strip():
            return None
    else:
        raise TypeError("JUnit report must be str or bytes")

    parser = ET.XMLParser(target=_NoDoctypeBuilder())
    try:
        parser.feed(report)
        return parser.close()
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None


def parse_junit_run(report: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its ``<testcase>`` results.

    Empty input and suites without test cases yield no results.  Duplicate
    identifiers inside one run are merged: failed beats passed beats skipped,
    and durations of executed cases are summed.

    Raises:
        TypeError: if ``report`` is neither ``str`` nor ``bytes``.
        ValueError: if the document has a DOCTYPE, is malformed, or has an
            invalid ``time`` attribute.  Messages never include document content.
    """
    root = _parse_root(report)
    if root is None:
        return ()

    merged: dict[str, tuple[str, float]] = {}
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        name = (element.get("name") or "").strip()
        classname = (element.get("classname") or "").strip()
        identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
        status = _case_status(element)
        duration = _case_duration(element) if status != SKIPPED else 0.0
        previous = merged.get(identifier)
        if previous is None:
            merged[identifier] = (status, duration)
            continue
        prev_status, prev_duration = previous
        best = max(status, prev_status, key=_STATUS_PRIORITY.__getitem__)
        merged[identifier] = (best, prev_duration + duration)

    return tuple(
        CaseResult(identifier=identifier, status=status, duration=duration)
        for identifier, (status, duration) in sorted(merged.items())
    )


def _classify(statuses: Sequence[str]) -> str:
    """Classify a non-empty sequence of executed statuses (oldest first)."""
    if all(status == PASSED for status in statuses):
        return STABLE_PASS
    if all(status == FAILED for status in statuses):
        return STABLE_FAIL
    first_fail = statuses.index(FAILED)
    if first_fail > 0 and all(s == PASSED for s in statuses[:first_fail]) and all(
        s == FAILED for s in statuses[first_fail:]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile of a non-empty sequence."""
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) with integers
    return ordered[rank - 1]


def analyze_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Classify tests across ordered JUnit XML reports (oldest run first).

    A test absent from a run contributes nothing for that run.  Any run that
    fails to parse makes the whole analysis fail.
    """
    history: dict[str, list[CaseResult]] = {}
    for report in runs:
        for result in parse_junit_run(report):
            history.setdefault(result.identifier, []).append(result)

    tests: list[TestStats] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        results = history[identifier]
        executed = [r for r in results if r.status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        statuses = [r.status for r in executed]
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        transitions = sum(
            1 for before, after in zip(statuses, statuses[1:]) if before != after
        )
        flakiness = (
            Fraction(transitions, len(statuses) - 1) if len(statuses) > 1 else Fraction(0)
        )
        tests.append(
            TestStats(
                identifier=identifier,
                classification=_classify(statuses),
                runs=len(results),
                executed=len(executed),
                passed=passed,
                failed=failed,
                skipped=len(results) - len(executed),
                pass_rate=Fraction(passed, len(executed)),
                flakiness=flakiness,
                duration_p95=_p95([r.duration for r in executed]),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )
