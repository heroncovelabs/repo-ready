"""Multi-run JUnit XML aggregation and deterministic flaky-test classification.

:func:`parse_junit_run` reads one JUnit XML report with
:mod:`xml.etree.ElementTree`.  Payloads containing a ``<!DOCTYPE`` or
``<!ENTITY`` token anywhere are rejected before parsing (fail-closed), so no
entity is ever defined or expanded.

:func:`analyze_runs` aggregates an ordered sequence of runs (oldest first) and
classifies every test as one of:

``stable_pass``
    executed at least once and never failed.
``stable_fail``
    executed at least once and failed in every executed run.
``flaky``
    executed with mixed outcomes, not a clean regression.
``newly_regressed``
    passed in every executed run before the latest one and failed in the
    latest executed run.

Tests that were only ever skipped have no executed outcome and are reported
in ``Report.skipped_only`` rather than classified.

Rates are exact :class:`fractions.Fraction` values.  Duration p95 uses the
nearest-rank method over the durations of executed (non-skipped) runs.
:func:`to_json` and :func:`to_markdown` render byte-for-byte deterministic
output.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


@dataclass(frozen=True)
class CaseResult:
    """One test case outcome inside one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestTriage:
    """Aggregated history and classification for one test identifier."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    runs_seen: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    transitions: int
    flakiness: Fraction
    duration_p95: float | None

    @property
    def failure_count(self) -> int:
        return self.failed


@dataclass(frozen=True)
class Report:
    """Aggregate result of analysing an ordered list of runs."""

    __test__ = False  # not a pytest test class

    run_count: int
    tests: tuple[TestTriage, ...]
    skipped_only: tuple[str, ...] = field(default_factory=tuple)

    def by_classification(self, classification: str) -> tuple[TestTriage, ...]:
        return tuple(t for t in self.tests if t.classification == classification)


def parse_junit_run(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into case results in document order.

    Works for ``<testsuites>`` or a bare ``<testsuite>`` root and ignores
    namespaces.  A case with ``<failure>``/``<error>`` fails, one with
    ``<skipped>`` is skipped, otherwise it passes.  Duplicate identifiers in
    one run collapse to a single outcome: failed if any copy failed, else
    skipped if every copy was skipped, else passed.  The ``time`` attribute
    is the duration in seconds (default 0.0).

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: on DOCTYPE/ENTITY tokens, malformed XML, or an invalid
            ``time`` attribute.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if _FORBIDDEN_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE/ENTITY declarations is rejected")
    if not text.strip():
        return ()
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None

    outcomes: dict[str, list[str]] = {}
    durations: dict[str, float] = {}
    order: list[str] = []
    for element in root.iter():
        if _local_name(element.tag) != "testcase":
            continue
        identifier = _identifier(element)
        status = _status(element)
        raw_time = (element.get("time") or "0").strip()
        try:
            seconds = float(raw_time)
        except ValueError:
            raise ValueError("invalid time attribute in JUnit XML") from None
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("invalid time attribute in JUnit XML")
        if identifier not in outcomes:
            outcomes[identifier] = []
            durations[identifier] = 0.0
            order.append(identifier)
        outcomes[identifier].append(status)
        durations[identifier] += seconds

    results = []
    for identifier in order:
        statuses = outcomes[identifier]
        if FAILED in statuses:
            status = FAILED
        elif all(s == SKIPPED for s in statuses):
            status = SKIPPED
        else:
            status = PASSED
        results.append(CaseResult(identifier, status, durations[identifier]))
    return tuple(results)


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _identifier(testcase: ET.Element) -> str:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    return ".".join(part for part in (classname, name) if part) or "<unnamed>"


def _status(testcase: ET.Element) -> str:
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        return FAILED
    if child_tags & _SKIPPED_TAGS:
        return SKIPPED
    return PASSED


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile; ``None`` for an empty sequence."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(Fraction(95, 100) * len(ordered))
    return ordered[max(rank, 1) - 1]


def _classify(executed: Sequence[str]) -> str:
    if all(s == PASSED for s in executed):
        return STABLE_PASS
    if all(s == FAILED for s in executed):
        return STABLE_FAIL
    if (
        executed[-1] == FAILED
        and len(executed) >= 2
        and all(s == PASSED for s in executed[:-1])
    ):
        return NEWLY_REGRESSED
    return FLAKY


def analyze_runs(runs: Iterable[Sequence[CaseResult]]) -> Report:
    """Aggregate ordered runs (oldest first) into a :class:`Report`.

    Each run is a sequence of :class:`CaseResult`.  Tests are ranked by
    flakiness (descending), then failure count (descending), then identifier.
    Only tests with at least one executed outcome are classified; skipped-only
    identifiers are listed in ``skipped_only``.
    """
    history: dict[str, list[tuple[str, float]]] = {}
    seen_runs: dict[str, int] = {}
    run_count = 0
    for run in runs:
        run_count += 1
        for case in run:
            seen_runs[case.identifier] = seen_runs.get(case.identifier, 0) + 1
            history.setdefault(case.identifier, []).append((case.status, case.duration))

    triaged: list[TestTriage] = []
    skipped_only: list[str] = []
    for identifier in sorted(history):
        entries = history[identifier]
        executed = [(s, d) for s, d in entries if s != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        statuses = [s for s, _ in executed]
        passed = statuses.count(PASSED)
        failed = statuses.count(FAILED)
        transitions = sum(1 for a, b in zip(statuses, statuses[1:]) if a != b)
        flakiness = (
            Fraction(transitions, len(statuses) - 1) if len(statuses) > 1 else Fraction(0)
        )
        triaged.append(
            TestTriage(
                identifier=identifier,
                classification=_classify(statuses),
                runs_seen=seen_runs[identifier],
                executed=len(statuses),
                passed=passed,
                failed=failed,
                skipped=len(entries) - len(executed),
                pass_rate=Fraction(passed, passed + failed),
                transitions=transitions,
                flakiness=flakiness,
                duration_p95=_p95([d for _, d in executed]),
            )
        )

    triaged.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return Report(
        run_count=run_count,
        tests=tuple(triaged),
        skipped_only=tuple(skipped_only),
    )


def _rate(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def to_dict(report: Report) -> dict:
    """Return a JSON-serialisable dict with exact rates as ``"p/q"`` strings."""
    return {
        "run_count": report.run_count,
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "runs_seen": t.runs_seen,
                "executed": t.executed,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": _rate(t.pass_rate),
                "transitions": t.transitions,
                "flakiness": _rate(t.flakiness),
                "duration_p95": t.duration_p95,
            }
            for t in report.tests
        ],
        "skipped_only": list(report.skipped_only),
    }


def to_json(report: Report) -> str:
    """Deterministic JSON (sorted keys, two-space indent, trailing newline)."""
    return json.dumps(to_dict(report), sort_keys=True, indent=2) + "\n"


def to_markdown(report: Report) -> str:
    """Markdown triage table in the same ranking order as ``report.tests``."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| # | Test | Classification | Pass rate | Flakiness | Failed | Runs | p95 (s) |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, t in enumerate(report.tests, start=1):
        p95 = "" if t.duration_p95 is None else f"{t.duration_p95:.3f}"
        lines.append(
            f"| {rank} | {t.identifier.replace('|', '\\|')} | {t.classification} | "
            f"{_rate(t.pass_rate)} | {_rate(t.flakiness)} | {t.failed} | "
            f"{t.executed} | {p95} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped only (not classified): " + ", ".join(report.skipped_only)]
    return "\n".join(lines) + "\n"
