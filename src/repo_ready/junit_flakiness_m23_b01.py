"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` turns one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) into per-case results using :mod:`xml.etree.ElementTree`.
Documents containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are
rejected with :class:`UnsafeXMLError` before parsing, so no entity is ever
defined or expanded.  Byte input must be UTF-8; anything else is rejected
rather than guessed.

``aggregate_runs`` takes the parsed runs oldest first and classifies every
test that executed (passed or failed) at least once:

- ``stable_pass``: every executed run passed;
- ``stable_fail``: every executed run failed;
- ``newly_regressed``: one or more passes followed only by failures, i.e. a
  single pass-to-fail transition at the end of the history;
- ``flaky``: any other mix of passes and failures.

Skipped runs are ignored for classification, pass rate and duration; tests
that were only ever skipped are listed separately.  Pass rates and flip rates
are exact :class:`~fractions.Fraction` values and the duration p95 uses the
nearest-rank method, so results never depend on float rounding.

``render_json`` and ``render_markdown`` emit the report ranked by flip rate,
then failure count (both descending), then test id.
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

_FAILURE_TAGS = frozenset({"failure", "error"})
_UNSAFE_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


class UnsafeXMLError(ValueError):
    """Raised when a report carries a DOCTYPE or ENTITY declaration."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test case in one run.

    ``test_id`` is ``classname.name`` (or just ``name`` without a class),
    ``outcome`` is :data:`PASSED`, :data:`FAILED` or :data:`SKIPPED` and
    ``duration`` is the reported ``time`` in seconds.
    """

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class TestStats:
    """Aggregated history of one test across all runs."""

    __test__ = False  # not a pytest test class

    test_id: str
    classification: str
    passes: int
    failures: int
    skips: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float
    history: tuple[str, ...]


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked statistics plus the ids of tests that never executed."""

    tests: tuple[TestStats, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse a JUnit XML report into case results in document order.

    Raises :class:`UnsafeXMLError` for DOCTYPE/ENTITY declarations and
    ``ValueError`` for undecodable, malformed or non-JUnit documents and for
    invalid ``time`` attributes.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("JUnit XML bytes must be UTF-8") from exc
    if not isinstance(document, str):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    if _UNSAFE_DECLARATION_RE.search(document):
        raise UnsafeXMLError("DOCTYPE and ENTITY declarations are not allowed")

    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise ValueError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise ValueError(f"unexpected JUnit XML root element <{root.tag}>")

    return tuple(_parse_case(case) for case in root.iter("testcase"))


def aggregate_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Classify every test across ``runs``, given oldest first.

    Duplicate ids within a run (e.g. reruns) count as separate attempts in
    report order.
    """
    histories: dict[str, list[CaseResult]] = {}
    for run in runs:
        for case in run:
            histories.setdefault(case.test_id, []).append(case)

    stats = []
    skipped_only = []
    for test_id, cases in histories.items():
        executed = [case for case in cases if case.outcome != SKIPPED]
        if executed:
            stats.append(_test_stats(test_id, executed, len(cases) - len(executed)))
        else:
            skipped_only.append(test_id)

    stats.sort(key=lambda s: (-s.flip_rate, -s.failures, s.test_id))
    return FlakinessReport(tests=tuple(stats), skipped_only=tuple(sorted(skipped_only)))


def render_json(report: FlakinessReport) -> str:
    """Render the report as deterministic, key-sorted JSON."""
    payload = {
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "test_id": s.test_id,
                "classification": s.classification,
                "passes": s.passes,
                "failures": s.failures,
                "skips": s.skips,
                "pass_rate": _fraction_text(s.pass_rate),
                "flip_rate": _fraction_text(s.flip_rate),
                "duration_p95": s.duration_p95,
                "history": list(s.history),
            }
            for rank, s in enumerate(report.tests, start=1)
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render the report as a Markdown triage table."""
    lines = [
        "| Rank | Test | Classification | Pass rate | Failures | Flip rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, s in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | `{_escape_cell(s.test_id)}` | {s.classification} "
            f"| {float(s.pass_rate):.2%} ({s.passes}/{s.passes + s.failures}) "
            f"| {s.failures} | {_fraction_text(s.flip_rate)} | {s.duration_p95:.3f} |"
        )
    if report.skipped_only:
        skipped = ", ".join(f"`{_escape_cell(test_id)}`" for test_id in report.skipped_only)
        lines.extend(["", f"Skipped in every run: {skipped}"])
    return "\n".join(lines) + "\n"


def _parse_case(case: ET.Element) -> CaseResult:
    name = case.get("name", "")
    classname = case.get("classname", "")
    test_id = f"{classname}.{name}" if classname else name
    if not test_id:
        raise ValueError("testcase without name or classname")

    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif "skipped" in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, _parse_duration(case.get("time"), test_id))


def _parse_duration(raw: str | None, test_id: str) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError as exc:
        raise ValueError(f"invalid time {raw!r} for {test_id}") from exc
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError(f"invalid time {raw!r} for {test_id}")
    return duration


def _test_stats(test_id: str, executed: list[CaseResult], skips: int) -> TestStats:
    history = tuple(case.outcome for case in executed)
    passes = history.count(PASSED)
    failures = len(history) - passes
    flips = sum(1 for prev, cur in zip(history, history[1:]) if prev != cur)
    flip_rate = Fraction(flips, len(history) - 1) if len(history) > 1 else Fraction(0)
    return TestStats(
        test_id=test_id,
        classification=_classify(history, passes, failures, flips),
        passes=passes,
        failures=failures,
        skips=skips,
        pass_rate=Fraction(passes, len(history)),
        flip_rate=flip_rate,
        duration_p95=_p95([case.duration for case in executed]),
        history=history,
    )


def _classify(history: tuple[str, ...], passes: int, failures: int, flips: int) -> str:
    if failures == 0:
        return STABLE_PASS
    if passes == 0:
        return STABLE_FAIL
    if flips == 1 and history[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    ordered = sorted(durations)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
