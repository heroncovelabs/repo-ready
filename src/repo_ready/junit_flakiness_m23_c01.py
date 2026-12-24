"""Classify flaky tests from JUnit XML reports of several ordered CI runs.

``parse_junit_xml`` reads one JUnit XML report (a ``<testsuites>`` or a single
``<testsuite>`` root) with :mod:`xml.etree.ElementTree`.  Reports containing a
``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected before parsing,
and byte input must be UTF-8, so entity expansion can never take place.

``classify_runs`` takes the parsed runs oldest first and assigns each test one
status, based on its executed (non-skipped) outcomes in run order:

- ``stable_pass``: every executed outcome passed;
- ``stable_fail``: every executed outcome failed;
- ``newly_regressed``: one or more passes followed only by failures;
- ``flaky``: any other mix of passes and failures;
- ``skipped``: the test was skipped in every run it appeared in.

Pass rates and flip rates are exact :class:`fractions.Fraction` values and the
duration p95 uses the nearest-rank method over executed outcomes.
``to_json`` and ``to_markdown`` render the results ranked by flip rate, then
failure count, then test id, so identical input always yields identical output.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
ALL_SKIPPED = "skipped"
STATUSES = (FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS, ALL_SKIPPED)

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FAILURE_TAGS = frozenset({"failure", "error"})
# Within one run a duplicated test keeps its worst outcome.
_OUTCOME_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitParseError(ValueError):
    """The report is not a well-formed, safe JUnit XML document."""


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one test case in one run; ``test_id`` is ``classname::name``."""

    test_id: str
    outcome: str
    duration: float


@dataclass(frozen=True)
class FlakinessRecord:
    """Aggregated history of one test across all runs it appeared in.

    ``outcomes`` lists the per-run outcomes oldest first.  ``pass_rate`` and
    ``flip_rate`` are ``None`` when the test never executed (or, for the flip
    rate, executed only once); ``duration_p95`` is ``None`` when it never ran.
    """

    test_id: str
    status: str
    outcomes: tuple[str, ...]
    passes: int
    failures: int
    skips: int
    flips: int
    pass_rate: Fraction | None
    flip_rate: Fraction | None
    duration_p95: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "outcomes": list(self.outcomes),
            "passes": self.passes,
            "failures": self.failures,
            "skips": self.skips,
            "flips": self.flips,
            "pass_rate": _fraction_text(self.pass_rate),
            "flip_rate": _fraction_text(self.flip_rate),
            "duration_p95": self.duration_p95,
        }


def parse_junit_xml(document: str | bytes) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    Raises :class:`JUnitParseError` for DOCTYPE/ENTITY declarations, non-UTF-8
    bytes, malformed XML, an unexpected root element, a test case without a
    name, or an invalid ``time`` attribute.
    """
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JUnitParseError("JUnit XML bytes must be UTF-8") from exc
    if not isinstance(document, str):
        raise TypeError(f"document must be str or bytes, not {type(document).__name__}")
    document = document.removeprefix(_BOM)
    if _FORBIDDEN_DECL_RE.search(document):
        raise JUnitParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise JUnitParseError(f"malformed JUnit XML: {exc}") from exc
    if root.tag not in ("testsuites", "testsuite"):
        raise JUnitParseError(f"unexpected root element <{root.tag}>")
    return tuple(_parse_case(case) for case in root.iter("testcase"))


def classify_runs(runs: Sequence[Iterable[CaseResult]]) -> list[FlakinessRecord]:
    """Aggregate ordered runs (oldest first) into ranked flakiness records."""
    histories: dict[str, list[CaseResult]] = {}
    for run in runs:
        merged: dict[str, CaseResult] = {}
        for case in run:
            previous = merged.get(case.test_id)
            if previous is None or (
                _OUTCOME_SEVERITY[case.outcome] > _OUTCOME_SEVERITY[previous.outcome]
            ):
                merged[case.test_id] = case
        for test_id, case in merged.items():
            histories.setdefault(test_id, []).append(case)
    records = [_build_record(test_id, cases) for test_id, cases in histories.items()]
    return sorted(records, key=_rank_key)


def analyze_reports(documents: Sequence[str | bytes]) -> list[FlakinessRecord]:
    """Parse JUnit XML reports of ordered runs (oldest first) and classify them."""
    return classify_runs([parse_junit_xml(document) for document in documents])


def to_json(records: Iterable[FlakinessRecord]) -> str:
    """Render ranked records and per-status counts as sorted, indented JSON."""
    ranked = sorted(records, key=_rank_key)
    summary = {status: 0 for status in STATUSES}
    for record in ranked:
        summary[record.status] += 1
    payload = {"summary": summary, "tests": [record.to_dict() for record in ranked]}
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def to_markdown(records: Iterable[FlakinessRecord]) -> str:
    """Render ranked records as a Markdown triage table."""
    lines = [
        "| Rank | Test | Status | Pass rate | Failures | Flips | Runs | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, record in enumerate(sorted(records, key=_rank_key), start=1):
        pass_rate = "n/a" if record.pass_rate is None else f"{float(record.pass_rate):.1%}"
        p95 = "n/a" if record.duration_p95 is None else f"{record.duration_p95:.3f}"
        test_id = record.test_id.replace("\\", "\\\\").replace("|", "\\|")
        lines.append(
            f"| {rank} | `{test_id}` | {record.status} | {pass_rate} | {record.failures}"
            f" | {record.flips} | {len(record.outcomes)} | {p95} |"
        )
    return "\n".join(lines) + "\n"


def _parse_case(case: ET.Element) -> CaseResult:
    name = (case.get("name") or "").strip()
    if not name:
        raise JUnitParseError("testcase element without a name")
    classname = (case.get("classname") or "").strip()
    test_id = f"{classname}::{name}" if classname else name
    raw_time = case.get("time", "0") or "0"
    try:
        duration = float(raw_time)
    except ValueError as exc:
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}") from exc
    if not duration >= 0 or duration == float("inf"):
        raise JUnitParseError(f"invalid time {raw_time!r} for {test_id}")
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        outcome = FAILED
    elif SKIPPED in child_tags:
        outcome = SKIPPED
    else:
        outcome = PASSED
    return CaseResult(test_id, outcome, duration)


def _build_record(test_id: str, cases: list[CaseResult]) -> FlakinessRecord:
    executed = [case for case in cases if case.outcome != SKIPPED]
    sequence = [case.outcome for case in executed]
    passes = sequence.count(PASSED)
    failures = sequence.count(FAILED)
    flips = sum(1 for before, after in zip(sequence, sequence[1:]) if before != after)
    return FlakinessRecord(
        test_id=test_id,
        status=_classify(sequence, passes, failures, flips),
        outcomes=tuple(case.outcome for case in cases),
        passes=passes,
        failures=failures,
        skips=len(cases) - len(executed),
        flips=flips,
        pass_rate=Fraction(passes, len(executed)) if executed else None,
        flip_rate=Fraction(flips, len(executed) - 1) if len(executed) > 1 else None,
        duration_p95=_p95([case.duration for case in executed]),
    )


def _classify(sequence: list[str], passes: int, failures: int, flips: int) -> str:
    if not sequence:
        return ALL_SKIPPED
    if not failures:
        return STABLE_PASS
    if not passes:
        return STABLE_FAIL
    if flips == 1 and sequence[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(durations: list[float]) -> float | None:
    """Nearest-rank 95th percentile: the ceil(0.95 * n)-th smallest value."""
    if not durations:
        return None
    rank = -(-95 * len(durations) // 100)
    return sorted(durations)[rank - 1]


def _rank_key(record: FlakinessRecord) -> tuple[Fraction, int, str]:
    return (-(record.flip_rate or Fraction(0)), -record.failures, record.test_id)


def _fraction_text(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"
