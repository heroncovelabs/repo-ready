"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is one JUnit XML document (``str`` or ``bytes``).  Runs are given
in chronological order; the order matters because the classifier looks at
outcome transitions across runs.

Parsing uses :class:`xml.etree.ElementTree.XMLParser` with a
:class:`~xml.etree.ElementTree.TreeBuilder` subclass as its target whose
``doctype()`` method refuses every DOCTYPE.  The parser itself therefore
decides whether a document declares entities, including UTF-16 documents
with or without a byte order mark, so no regex or byte search is relied on.
Any refused or malformed document raises :class:`JUnitInputError`, whose
message never includes document content.

Per-test classification (``executed`` = runs where the test passed or failed;
skipped runs are never executed):

* ``stable_pass``      – executed at least once, never failed.
* ``stable_fail``      – executed at least once, never passed.
* ``newly_regressed``  – passed in every executed run before a trailing run of
  failures, and the latest executed run failed.
* ``flaky``            – any other mixture of passes and failures.

Tests that were only ever skipped have no executed outcome and are reported
in ``skipped_only`` rather than classified.

Pass rate is ``passed / executed`` and flip rate is the fraction of adjacent
executed run pairs whose outcome changed.  Duration p95 is the nearest-rank
95th percentile of all recorded durations for the test.  Both ratios are
computed with :class:`fractions.Fraction` and only converted to ``float`` for
output.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


class JUnitInputError(ValueError):
    """A run could not be read safely (DOCTYPE, malformed or bad values)."""


class _RefusingTreeBuilder(ET.TreeBuilder):
    """Tree builder that makes the XML parser reject any DOCTYPE declaration."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise JUnitInputError("JUnit XML with a DOCTYPE declaration is refused")


@dataclass(frozen=True)
class CaseResult:
    """One normalized ``<testcase>`` from a single run."""

    identifier: str
    status: str
    duration_s: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated outcomes for one test across ordered runs."""

    identifier: str
    runs_seen: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flip_rate: float
    duration_p95_s: float
    classification: str | None
    outcomes: tuple[str, ...] = field(default=())

    @property
    def executed(self) -> int:
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Result of aggregating ordered CI runs."""

    run_count: int
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests per classification, all labels always present."""
        result = {label: 0 for label in CLASSIFICATIONS}
        for test in self.tests:
            if test.classification is not None:
                result[test.classification] += 1
        return result


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(value: str | None) -> float:
    if value is None or not value.strip():
        return 0.0
    try:
        seconds = float(value)
    except ValueError:
        raise JUnitInputError("testcase time is not a number") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise JUnitInputError("testcase time must be finite and non-negative")
    return seconds


def _case_from_element(element: ET.Element) -> CaseResult:
    name = (element.get("name") or "").strip()
    classname = (element.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"

    child_tags = {_local_name(child.tag) for child in element}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(
        identifier=identifier,
        status=status,
        duration_s=_parse_duration(element.get("time")),
    )


def parse_junit_run(report: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML report into its test cases, in document order.

    Empty or whitespace-only input yields no cases (an empty suite).  Every
    ``<testcase>`` is counted whatever its nesting; namespaces are ignored.

    Raises:
        TypeError: if ``report`` is neither ``str`` nor ``bytes``.
        JUnitInputError: if the document declares a DOCTYPE (refused by the
            parser's own callback), is malformed, or has a bad ``time``.
    """
    if not isinstance(report, (str, bytes)):
        raise TypeError("report must be str or bytes")
    if not report.strip():
        return []

    parser = ET.XMLParser(target=_RefusingTreeBuilder())
    try:
        parser.feed(report)
        root = parser.close()
    except JUnitInputError:
        raise
    except ET.ParseError as exc:
        line, column = exc.position
        raise JUnitInputError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return [
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    ]


def _merge_run(cases: Iterable[CaseResult]) -> dict[str, tuple[str, float]]:
    """Collapse duplicate identifiers within one run.

    A failure in any duplicate makes the test failed; otherwise a pass makes it
    passed; otherwise it is skipped.  Durations are summed.
    """
    merged: dict[str, tuple[str, float]] = {}
    for case in cases:
        status, total = merged.get(case.identifier, (SKIPPED, 0.0))
        merged[case.identifier] = (
            _worse(status, case.status),
            total + case.duration_s,
        )
    return merged


_RANK = {FAILED: 2, PASSED: 1, SKIPPED: 0}


def _worse(a: str, b: str) -> str:
    return a if _RANK[a] >= _RANK[b] else b


def _classify(outcomes: Sequence[str]) -> str | None:
    """Classify the executed (passed/failed) outcome sequence, oldest first."""
    executed = [o for o in outcomes if o != SKIPPED]
    if not executed:
        return None
    if FAILED not in executed:
        return STABLE_PASS
    if PASSED not in executed:
        return STABLE_FAIL
    trailing = 0
    for status in reversed(executed):
        if status != FAILED:
            break
        trailing += 1
    if trailing and all(status == PASSED for status in executed[:-trailing]):
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _flip_fraction(outcomes: Sequence[str]) -> Fraction:
    """Fraction of adjacent executed outcome pairs whose status changed."""
    executed = [o for o in outcomes if o != SKIPPED]
    if len(executed) < 2:
        return Fraction(0)
    flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    return Fraction(flips, len(executed) - 1)


def _history(identifier: str, runs: Sequence[tuple[str, float] | None]) -> TestHistory:
    outcomes: list[str] = []
    durations: list[float] = []
    for run in runs:
        if run is None:
            continue
        status, duration = run
        outcomes.append(status)
        durations.append(duration)

    executed = [o for o in outcomes if o != SKIPPED]
    passed = executed.count(PASSED)
    failed = executed.count(FAILED)
    pass_rate = Fraction(passed, len(executed)) if executed else Fraction(0)
    return TestHistory(
        identifier=identifier,
        runs_seen=len(outcomes),
        passed=passed,
        failed=failed,
        skipped=outcomes.count(SKIPPED),
        pass_rate=float(pass_rate),
        flip_rate=float(_flip_fraction(outcomes)),
        duration_p95_s=_p95(durations) if durations else 0.0,
        classification=_classify(outcomes),
        outcomes=tuple(outcomes),
    )


def _rank_key(test: TestHistory) -> tuple[Fraction, int, str]:
    """Most flaky first, then most failed runs, then identifier."""
    return (-_flip_fraction(test.outcomes), -test.failed, test.identifier)


def analyze_junit_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Aggregate ordered JUnit XML runs into a :class:`FlakinessReport`.

    ``runs[0]`` is the oldest run.  An empty sequence, or runs with empty
    suites, produce a report with no classified tests.  Tests are ranked by
    flip rate (most flaky first), then failed-run count (most first), then
    identifier.

    Raises:
        TypeError: if ``runs`` is not a sequence of ``str``/``bytes``.
        JUnitInputError: if any run is refused or malformed.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of JUnit XML reports")
    parsed = [_merge_run(parse_junit_run(report)) for report in runs]

    identifiers = sorted({ident for run in parsed for ident in run})
    histories = [
        _history(ident, [run.get(ident) for run in parsed]) for ident in identifiers
    ]
    classified = [h for h in histories if h.classification is not None]
    skipped_only = tuple(h.identifier for h in histories if h.classification is None)
    classified.sort(key=_rank_key)
    return FlakinessReport(
        run_count=len(parsed),
        tests=tuple(classified),
        skipped_only=skipped_only,
    )


def report_to_dict(report: FlakinessReport) -> dict[str, Any]:
    """Return a JSON-ready mapping; test order is the ranking order."""
    return {
        "run_count": report.run_count,
        "classification_counts": report.counts(),
        "skipped_only": sorted(report.skipped_only),
        "tests": [
            {
                "identifier": test.identifier,
                "classification": test.classification,
                "runs_seen": test.runs_seen,
                "executed": test.executed,
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": test.pass_rate,
                "flip_rate": test.flip_rate,
                "failure_count": test.failed,
                "duration_p95_s": test.duration_p95_s,
                "outcomes": list(test.outcomes),
            }
            for test in report.tests
        ],
    }


def report_to_json(report: FlakinessReport) -> str:
    """Deterministic JSON: sorted keys, fixed indentation, trailing newline."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table ranked by flakiness, then failure count."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analyzed: {report.run_count}",
        "",
        "| Rank | Test | Classification | Pass rate | Flip rate | "
        "Failures | Runs | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, test in enumerate(report.tests, start=1):
        lines.append(
            "| {rank} | {name} | {cls} | {pass_rate:.4f} | {flip:.4f} | "
            "{failed} | {runs} | {p95:.3f} |".format(
                rank=rank,
                name=_md_cell(test.identifier),
                cls=test.classification,
                pass_rate=test.pass_rate,
                flip=test.flip_rate,
                failed=test.failed,
                runs=test.executed,
                p95=test.duration_p95_s,
            )
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run (not classified):", ""]
        lines += [f"- {_md_cell(name)}" for name in sorted(report.skipped_only)]
    return "\n".join(lines) + "\n"
