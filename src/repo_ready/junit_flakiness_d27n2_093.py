"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

``analyze_runs`` takes JUnit XML reports in CI run order (oldest first).  Each
``<testcase>`` contributes one outcome: a ``<failure>`` or ``<error>`` child is
a failure, a ``<skipped>`` child is a skip, anything else is a pass.  Skipped
outcomes are counted but do not enter the pass rate, the flip count or the
classification.

Classification of a test from its executed (non-skipped) outcomes, in order:

* ``stable_pass``: every executed outcome is a pass.
* ``stable_fail``: every executed outcome is a failure.
* ``newly_regressed``: passes followed only by failures (at least one pass
  before the first failure).
* ``flaky``: any other mix of passes and failures.

Tests with no executed outcome at all (only skips) are not classified; they are
listed in ``skipped_only`` instead.

XML is parsed with :mod:`xml.etree.ElementTree` through a parser whose target
raises from ``doctype()``.  The parser itself therefore refuses any DOCTYPE
(the only place entities can be declared), whatever the byte encoding, including
UTF-16 without a byte order mark, and whether the input is bytes or text.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

PASS = "pass"
FAIL = "fail"
SKIP = "skip"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_ROOT_TAGS = frozenset({"testsuites", "testsuite"})


class _DoctypeRefused(ValueError):
    """Raised by the parser target when a DOCTYPE declaration is seen."""


class _RefusingTreeBuilder(ET.TreeBuilder):
    """Tree builder that makes the parser refuse any DOCTYPE declaration."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise _DoctypeRefused("JUnit XML with a DOCTYPE declaration is refused")


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one ``<testcase>`` in one report."""

    identifier: str
    status: str  # PASS, FAIL or SKIP
    duration_s: float | None


@dataclass(frozen=True)
class TestVerdict:
    """Aggregated multi-run verdict for one test identifier."""

    identifier: str
    classification: str
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flips: int
    flakiness: float
    p95_duration_s: float | None
    rank: int

    @property
    def pass_rate_fraction(self) -> str:
        """Exact pass rate as ``passed/executed``."""
        return f"{self.passed}/{self.executed}"


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`.

    ``tests`` is ranked by flakiness (descending), then failure count
    (descending), then identifier (ascending).
    """

    run_count: int
    tests: tuple[TestVerdict, ...]
    skipped_only: tuple[str, ...] = field(default=())

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, every class present."""
        tally = Counter(verdict.classification for verdict in self.tests)
        return {name: tally.get(name, 0) for name in CLASSIFICATIONS}

    def to_dict(self) -> dict[str, Any]:
        """Plain, JSON-serialisable representation."""
        return {
            "run_count": self.run_count,
            "test_count": len(self.tests),
            "counts": self.counts(),
            "skipped_only": list(self.skipped_only),
            "tests": [
                {
                    "rank": verdict.rank,
                    "identifier": verdict.identifier,
                    "classification": verdict.classification,
                    "executed": verdict.executed,
                    "passed": verdict.passed,
                    "failed": verdict.failed,
                    "skipped": verdict.skipped,
                    "pass_rate": verdict.pass_rate,
                    "pass_rate_fraction": verdict.pass_rate_fraction,
                    "flips": verdict.flips,
                    "flakiness": verdict.flakiness,
                    "p95_duration_s": verdict.p95_duration_s,
                }
                for verdict in self.tests
            ],
        }

    def to_json(self) -> str:
        """Deterministic JSON: sorted keys, two-space indent, trailing newline."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n"

    def to_markdown(self) -> str:
        """Deterministic Markdown triage table, in rank order."""
        lines = [
            "# Flaky test triage",
            "",
            f"Runs analysed: {self.run_count}. Tests classified: {len(self.tests)}.",
            "",
            "| Rank | Test | Classification | Runs | Pass rate | Flips "
            "| Flakiness | Failures | p95 (s) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for verdict in self.tests:
            p95 = "" if verdict.p95_duration_s is None else f"{verdict.p95_duration_s:g}"
            lines.append(
                "| {rank} | {test} | {cls} | {runs} | {rate} | {flips} | {flak:.4f} "
                "| {failed} | {p95} |".format(
                    rank=verdict.rank,
                    test=_escape_cell(verdict.identifier),
                    cls=verdict.classification,
                    runs=verdict.executed,
                    rate=f"{verdict.pass_rate_fraction} ({verdict.pass_rate:.4f})",
                    flips=verdict.flips,
                    flak=verdict.flakiness,
                    failed=verdict.failed,
                    p95=p95,
                )
            )
        if self.skipped_only:
            lines.extend(["", "Skipped in every run (not classified):", ""])
            lines.extend(f"- {_escape_cell(name)}" for name in self.skipped_only)
        return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    """Make ``text`` safe inside a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def _case_result(testcase: ET.Element) -> CaseResult:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAIL
    elif child_tags & _SKIPPED_TAGS:
        status = SKIP
    else:
        status = PASS
    return CaseResult(
        identifier=identifier,
        status=status,
        duration_s=_parse_duration(testcase.get("time")),
    )


def parse_junit_report(data: bytes | str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case outcomes, in document order.

    ``data`` may be bytes (any encoding the XML parser supports, with or
    without a byte order mark) or text.  Empty or whitespace-only input is an
    empty report.

    Raises:
        TypeError: if ``data`` is neither bytes nor str.
        ValueError: if the document has a DOCTYPE (refused by the parser, so no
            entity is ever declared), is malformed, or its root is not
            ``testsuites`` or ``testsuite``.  Messages never echo document content.
    """
    if isinstance(data, str):
        if not data.strip():
            return ()
    elif isinstance(data, (bytes, bytearray)):
        if not data.strip():
            return ()
        data = bytes(data)
    else:
        raise TypeError("JUnit report must be bytes or str")

    parser = ET.XMLParser(target=_RefusingTreeBuilder())
    try:
        parser.feed(data)
        root = parser.close()
    except _DoctypeRefused:
        raise ValueError("JUnit XML with a DOCTYPE declaration is refused") from None
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    if _local_name(root.tag) not in _ROOT_TAGS:
        raise ValueError("JUnit XML root must be testsuites or testsuite")
    return tuple(
        _case_result(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, using exact integer rank arithmetic."""
    if not values:
        return None
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n)
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    if all(outcome == PASS for outcome in outcomes):
        return STABLE_PASS
    if all(outcome == FAIL for outcome in outcomes):
        return STABLE_FAIL
    first_fail = outcomes.index(FAIL)
    if first_fail > 0 and all(outcome == FAIL for outcome in outcomes[first_fail:]):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(reports: Iterable[bytes | str]) -> FlakinessReport:
    """Aggregate JUnit XML reports given in CI run order (oldest first).

    Raises:
        TypeError, ValueError: as for :func:`parse_junit_report`, for any report.
    """
    per_test: dict[str, list[CaseResult]] = {}
    run_count = 0
    for report in reports:
        run_count += 1
        for case in parse_junit_report(report):
            per_test.setdefault(case.identifier, []).append(case)

    verdicts: list[TestVerdict] = []
    skipped_only: list[str] = []
    for identifier in sorted(per_test):
        cases = per_test[identifier]
        executed_cases = [case for case in cases if case.status != SKIP]
        if not executed_cases:
            skipped_only.append(identifier)
            continue
        outcomes = [case.status for case in executed_cases]
        executed = len(outcomes)
        passed = outcomes.count(PASS)
        failed = executed - passed
        flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
        flakiness = flips / (executed - 1) if executed > 1 else 0.0
        durations = [
            case.duration_s
            for case in executed_cases
            if case.duration_s is not None
        ]
        verdicts.append(
            TestVerdict(
                identifier=identifier,
                classification=_classify(outcomes),
                executed=executed,
                passed=passed,
                failed=failed,
                skipped=len(cases) - executed,
                pass_rate=passed / executed,
                flips=flips,
                flakiness=flakiness,
                p95_duration_s=_p95(durations),
                rank=0,
            )
        )

    verdicts.sort(key=lambda v: (-v.flakiness, -v.failed, v.identifier))
    ranked = tuple(
        TestVerdict(**{**v.__dict__, "rank": position})
        for position, v in enumerate(verdicts, start=1)
    )
    return FlakinessReport(
        run_count=run_count,
        tests=ranked,
        skipped_only=tuple(skipped_only),
    )
