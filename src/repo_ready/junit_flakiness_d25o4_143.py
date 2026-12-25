"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

Each run is one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``), parsed with :mod:`xml.etree.ElementTree`.  Documents
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration are rejected before
parsing, so no entity is ever defined or expanded; malformed XML is rejected
too.  Failure messages and captured output are never read.

Runs are given oldest first.  For every test the executed (non-skipped)
outcomes are classified in run order:

* ``stable_pass`` - every executed run passed;
* ``stable_fail`` - every executed run failed;
* ``newly_regressed`` - one or more passes followed only by failures, i.e. a
  single pass-to-fail transition that has not recovered;
* ``flaky`` - any other mix of passes and failures.

Tests that were skipped (or absent) in every run cannot be classified and are
listed separately as ``never_executed``.  Pass rates are exact fractions of
executed runs and the duration p95 uses the nearest-rank method over the
executed runs' ``time`` attributes.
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
ABSENT = "absent"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_FAILURE_TAGS = frozenset({"failure", "error"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})
# Within one run a test reported several times keeps its worst outcome.
_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_REGRESSION_RE = re.compile(r"P+F+")


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one test in one run; ``duration`` is ``None`` if unknown."""

    status: str
    duration: float | None


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    outcomes: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    flips: int
    pass_rate: Fraction
    duration_p95: float | None

    @property
    def executed(self) -> int:
        """Number of runs in which the test passed or failed."""
        return self.passed + self.failed

    @property
    def flip_rate(self) -> Fraction:
        """Share of consecutive executed runs whose outcome changed."""
        if self.executed < 2:
            return Fraction(0)
        return Fraction(self.flips, self.executed - 1)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping of this entry."""
        return {
            "test_id": self.test_id,
            "classification": self.classification,
            "outcomes": list(self.outcomes),
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "executed": self.executed,
            "flips": self.flips,
            "flip_rate": float(self.flip_rate),
            "pass_rate": float(self.pass_rate),
            "duration_p95": self.duration_p95,
        }


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test plus never-run tests."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    never_executed: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping of the report."""
        counts = {name: 0 for name in (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)}
        for entry in self.tests:
            counts[entry.classification] += 1
        return {
            "run_count": self.run_count,
            "summary": counts,
            "tests": [entry.to_dict() for entry in self.tests],
            "never_executed": list(self.never_executed),
        }


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float | None:
    """Parse a ``time`` attribute; blank means unknown, garbage is an error."""
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("invalid testcase time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid testcase time attribute")
    return value


def _case_result(testcase: ET.Element) -> tuple[str, CaseResult]:
    """Return the identifier and outcome of one ``<testcase>`` element."""
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    test_id = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return test_id, CaseResult(status, _parse_duration(testcase.get("time")))


def _merge(first: CaseResult, second: CaseResult) -> CaseResult:
    """Combine two reports of the same test in one run."""
    status = max(first.status, second.status, key=_SEVERITY.__getitem__)
    durations = [d for d in (first.duration, second.duration) if d is not None]
    return CaseResult(status, max(durations) if durations else None)


def parse_run(xml_text: str) -> dict[str, CaseResult]:
    """Parse one JUnit XML run into ``{test_id: CaseResult}``.

    The identifier is ``classname.name`` (or just ``name``).  A case with a
    ``<failure>`` or ``<error>`` child failed, one with ``<skipped>`` was
    skipped, any other passed.  A suite without test cases yields ``{}``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: on DOCTYPE/ENTITY declarations, malformed XML, a root
            other than ``<testsuites>``/``<testsuite>`` or an invalid
            ``time``.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    if _FORBIDDEN_DECL_RE.search(xml_text):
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
        test_id, result = _case_result(element)
        previous = results.get(test_id)
        results[test_id] = result if previous is None else _merge(previous, result)
    return results


def _p95(durations: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` without samples."""
    if not durations:
        return None
    ordered = sorted(durations)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) in exact integers
    return ordered[rank - 1]


def _classify(executed: str) -> str:
    """Classify a run-ordered string of ``P``/``F`` executed outcomes."""
    if "F" not in executed:
        return STABLE_PASS
    if "P" not in executed:
        return STABLE_FAIL
    if _REGRESSION_RE.fullmatch(executed):
        return NEWLY_REGRESSED
    return FLAKY


def _rank_key(entry: TestFlakiness) -> tuple[Fraction, int, int, str]:
    """Most flaky first, then most failures, then most flips, then by id."""
    return (-entry.flip_rate, -entry.failed, -entry.flips, entry.test_id)


def classify_runs(runs: Sequence[str]) -> FlakinessReport:
    """Parse ordered JUnit XML runs (oldest first) and classify every test.

    Tests are ranked by flip rate, then failure count, then flip count, then
    identifier, so the output is fully deterministic.
    """
    parsed = [parse_run(xml_text) for xml_text in runs]
    test_ids = sorted({test_id for run in parsed for test_id in run})

    tests: list[TestFlakiness] = []
    never_executed: list[str] = []
    for test_id in test_ids:
        results = [run.get(test_id) for run in parsed]
        outcomes = tuple(ABSENT if r is None else r.status for r in results)
        executed_results = [r for r in results if r is not None and r.status != SKIPPED]
        if not executed_results:
            never_executed.append(test_id)
            continue

        executed = "".join("P" if r.status == PASSED else "F" for r in executed_results)
        passed = executed.count("P")
        tests.append(
            TestFlakiness(
                test_id=test_id,
                classification=_classify(executed),
                outcomes=outcomes,
                passed=passed,
                failed=executed.count("F"),
                skipped=outcomes.count(SKIPPED),
                flips=sum(a != b for a, b in zip(executed, executed[1:])),
                pass_rate=Fraction(passed, len(executed)),
                duration_p95=_p95(
                    [r.duration for r in executed_results if r.duration is not None]
                ),
            )
        )

    return FlakinessReport(
        run_count=len(parsed),
        tests=tuple(sorted(tests, key=_rank_key)),
        never_executed=tuple(never_executed),
    )


def to_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def _md_cell(text: str) -> str:
    """Escape text for a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Render the ranked report as a Markdown triage table."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped | Flips | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, entry in enumerate(report.tests, start=1):
        p95 = "-" if entry.duration_p95 is None else f"{entry.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {_md_cell(entry.test_id)} | {entry.classification} "
            f"| {float(entry.pass_rate) * 100:.2f}% ({entry.passed}/{entry.executed}) "
            f"| {entry.passed} | {entry.failed} | {entry.skipped} | {entry.flips} | {p95} |"
        )
    if not report.tests:
        lines.append("| - | _no executed tests_ | - | - | - | - | - | - | - |")
    if report.never_executed:
        lines += ["", "Never executed: " + ", ".join(_md_cell(t) for t in report.never_executed)]
    return "\n".join(lines) + "\n"
