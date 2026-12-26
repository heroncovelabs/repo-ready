"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

Each CI run is a ``(run_id, report)`` pair where ``report`` is a JUnit XML
document (``str`` or UTF-8 ``bytes``) with a ``<testsuites>`` or ``<testsuite>``
root.  Runs must be given in chronological order; the order defines the
transitions used for classification.

Parsing uses :mod:`xml.etree.ElementTree`.  Any ``<!`` construct other than a
comment or CDATA section (``<!DOCTYPE``, ``<!ENTITY``, ...) is rejected before
parsing, so no entity is ever defined or expanded.  Rejection is fail-closed:
a :class:`JUnitSecurityError` is raised and nothing is parsed.

Per test identifier (``classname.name``) the outcomes of the runs are reduced
to an ordered sequence of ``passed`` / ``failed`` results, ignoring runs in
which the test was skipped.  The classification is:

* ``stable_pass``      – executed at least once and never failed.
* ``stable_fail``      – executed at least once and always failed.
* ``newly_regressed``  – passed for a prefix of the executed runs, then failed
  on every run from the first failure onwards (a pass-to-fail regression that
  is still failing).
* ``flaky``            – any other mixture of passes and failures.
* tests that were only ever skipped are listed under ``skipped_only`` and are
  not classified.

The flakiness score is ``transitions / (executed - 1)``, where a transition is
a change of status between consecutive executed runs.  Triage ranking sorts by
flakiness (descending), failure count (descending), then identifier.  Pass
rates are exact fractions; durations are summarised with the nearest-rank p95.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Union

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CATEGORIES = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

_FAILURE_TAGS = frozenset({"failure", "error"})
# Any "<!" that does not open a comment or CDATA section is a DOCTYPE, ENTITY
# or other markup declaration, all of which are refused.
_DECLARATION_RE = re.compile(r"<!(?!--|\[CDATA\[)")

Report = Union[str, bytes]


class JUnitSecurityError(ValueError):
    """Raised when a report contains a DOCTYPE or entity declaration."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one testcase element."""

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestHistory:
    """Aggregated history of one test identifier across runs."""

    identifier: str
    category: str | None
    statuses: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction | None
    transitions: int
    flakiness: Fraction
    duration_p95: float | None

    @property
    def executed(self) -> int:
        return self.passed + self.failed


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`analyze_runs`."""

    run_ids: tuple[str, ...]
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...]
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def ranked(self) -> tuple[TestHistory, ...]:
        """Classified tests ranked for triage (most flaky/failing first)."""
        classified = [t for t in self.tests if t.category is not None]
        return tuple(sorted(classified, key=_rank_key))


def _rank_key(test: TestHistory) -> tuple:
    return (-test.flakiness, -test.failed, test.identifier)


def parse_junit_xml(report: Report) -> list[CaseResult]:
    """Return the testcases of a JUnit XML report in document order.

    Raises:
        JUnitSecurityError: if the report contains a DOCTYPE or any other
            markup declaration (fail-closed, before parsing).
        ValueError: if the report is not well-formed, has an unexpected root
            element, or contains an invalid ``time`` attribute.
    """
    text = _as_text(report)
    if _DECLARATION_RE.search(text):
        raise JUnitSecurityError(
            "JUnit report rejected: DOCTYPE/ENTITY declarations are not allowed"
        )
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"malformed JUnit XML: {exc.code}") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise ValueError(f"unexpected JUnit root element: {root.tag!r}")

    cases: list[CaseResult] = []
    for case in root.iter("testcase"):
        cases.append(_parse_case(case))
    return cases


def _as_text(report: Report) -> str:
    if isinstance(report, bytes):
        try:
            return report.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("JUnit report is not valid UTF-8") from None
    if isinstance(report, str):
        return report
    raise TypeError("JUnit report must be str or bytes")


def _parse_case(element: ET.Element) -> CaseResult:
    name = element.get("name", "")
    classname = element.get("classname", "")
    identifier = f"{classname}.{name}" if classname else name
    if not identifier:
        raise ValueError("testcase without a name")

    children = {child.tag for child in element}
    if children & _FAILURE_TAGS:
        status = FAILED
    elif "skipped" in children:
        status = SKIPPED
    else:
        status = PASSED

    raw_time = element.get("time")
    duration = 0.0
    if raw_time is not None and raw_time.strip():
        try:
            duration = float(raw_time)
        except ValueError:
            raise ValueError(f"invalid time for testcase {identifier!r}") from None
        if not math.isfinite(duration) or duration < 0:
            raise ValueError(f"invalid time for testcase {identifier!r}")
    return CaseResult(identifier, status, duration)


def _run_outcomes(cases: Iterable[CaseResult]) -> dict[str, tuple[str, float]]:
    """Collapse one run's cases per identifier.

    A test is failed if any of its cases failed, else passed if any passed,
    else skipped.  Durations of duplicate cases are summed.
    """
    merged: dict[str, tuple[str, float]] = {}
    for case in cases:
        status, total = merged.get(case.identifier, (SKIPPED, 0.0))
        if case.status == FAILED or status == FAILED:
            new_status = FAILED
        elif case.status == PASSED or status == PASSED:
            new_status = PASSED
        else:
            new_status = SKIPPED
        merged[case.identifier] = (new_status, total + case.duration)
    return merged


def nearest_rank_p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` for an empty sequence."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(95 * len(ordered) / 100)
    return ordered[rank - 1]


def _classify(statuses: Sequence[str]) -> str | None:
    if not statuses:
        return None
    if all(s == PASSED for s in statuses):
        return STABLE_PASS
    if all(s == FAILED for s in statuses):
        return STABLE_FAIL
    first_fail = statuses.index(FAILED)
    if (
        first_fail >= 1
        and all(s == PASSED for s in statuses[:first_fail])
        and all(s == FAILED for s in statuses[first_fail:])
    ):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Sequence[tuple[str, Report]]) -> FlakinessReport:
    """Aggregate ordered CI runs and classify every test identifier.

    ``runs`` is a sequence of ``(run_id, junit_xml)`` in chronological order.
    An empty sequence (or runs with empty suites) yields an empty report.
    """
    run_ids: list[str] = []
    per_run: list[dict[str, tuple[str, float]]] = []
    for run_id, report in runs:
        run_ids.append(str(run_id))
        per_run.append(_run_outcomes(parse_junit_xml(report)))

    identifiers = sorted({ident for outcomes in per_run for ident in outcomes})
    tests: list[TestHistory] = []
    skipped_only: list[str] = []
    for ident in identifiers:
        seq: list[tuple[str, float]] = []
        skipped = 0
        for outcomes in per_run:
            if ident not in outcomes:
                continue
            status, duration = outcomes[ident]
            if status == SKIPPED:
                skipped += 1
            else:
                seq.append((status, duration))
        statuses = tuple(status for status, _ in seq)
        if not statuses:
            skipped_only.append(ident)
            continue
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        flakiness = (
            Fraction(transitions, len(statuses) - 1) if len(statuses) > 1 else Fraction(0)
        )
        tests.append(
            TestHistory(
                identifier=ident,
                category=_classify(statuses),
                statuses=statuses,
                passed=passed,
                failed=failed,
                skipped=skipped,
                pass_rate=Fraction(passed, passed + failed),
                transitions=transitions,
                flakiness=flakiness,
                duration_p95=nearest_rank_p95([d for _, d in seq]),
            )
        )

    counts = {category: 0 for category in CATEGORIES}
    for test in tests:
        counts[test.category] += 1
    counts["skipped_only"] = len(skipped_only)
    return FlakinessReport(
        run_ids=tuple(run_ids),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
        counts=counts,
    )


def _fraction_str(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"


def _ratio_float(value: Fraction | None) -> float | None:
    return None if value is None else round(float(value), 6)


def _test_dict(test: TestHistory, rank: int | None) -> dict:
    return {
        "identifier": test.identifier,
        "category": test.category,
        "rank": rank,
        "statuses": list(test.statuses),
        "passed": test.passed,
        "failed": test.failed,
        "skipped": test.skipped,
        "executed": test.executed,
        "pass_rate": _ratio_float(test.pass_rate),
        "pass_rate_exact": _fraction_str(test.pass_rate),
        "transitions": test.transitions,
        "flakiness": _ratio_float(test.flakiness),
        "flakiness_exact": _fraction_str(test.flakiness),
        "duration_p95": None if test.duration_p95 is None else round(test.duration_p95, 6),
    }


def to_dict(report: FlakinessReport) -> dict:
    """Return a JSON-serialisable dict with deterministic ordering."""
    ranked = report.ranked
    rank_of = {test.identifier: i + 1 for i, test in enumerate(ranked)}
    return {
        "runs": list(report.run_ids),
        "counts": {key: report.counts[key] for key in sorted(report.counts)},
        "tests": [
            _test_dict(test, rank_of.get(test.identifier)) for test in report.tests
        ],
        "triage": [_test_dict(test, rank_of[test.identifier]) for test in ranked],
        "skipped_only": sorted(report.skipped_only),
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON (sorted keys, stable ordering)."""
    return json.dumps(to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table ranked by flakiness, then failure count."""
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {len(report.run_ids)}",
        "",
        "| Rank | Test | Category | Passed/Executed | Pass rate | Failed "
        "| Transitions | Flakiness | p95 (s) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, test in enumerate(report.ranked, start=1):
        p95 = "" if test.duration_p95 is None else f"{test.duration_p95:.3f}"
        pass_rate = "" if test.pass_rate is None else f"{float(test.pass_rate):.4f}"
        lines.append(
            f"| {i} | {_md_cell(test.identifier)} | {test.category} "
            f"| {test.passed}/{test.executed} | {pass_rate} | {test.failed} "
            f"| {test.transitions} | {float(test.flakiness):.4f} | {p95} |"
        )
    if not report.ranked:
        lines.append("| - | (no classified tests) | | | | | | | |")
    lines.append("")
    lines.append("## Category counts")
    lines.append("")
    lines.append("| Category | Count |")
    lines.append("| --- | ---: |")
    for key in sorted(report.counts):
        lines.append(f"| {key} | {report.counts[key]} |")
    if report.skipped_only:
        lines.append("")
        lines.append("Skipped in every run (not classified): "
                     + ", ".join(_md_cell(s) for s in sorted(report.skipped_only)))
    return "\n".join(lines) + "\n"
