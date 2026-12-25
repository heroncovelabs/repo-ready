"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

``parse_junit_xml`` turns one JUnit XML report (``<testsuites>`` or
``<testsuite>`` root, namespaces ignored) into ordered :class:`CaseResult`
records carrying the outcome and the ``time`` attribute in seconds.  Documents
containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

``classify_runs`` aggregates an ordered sequence of CI runs (oldest first) and
assigns each test one classification:

* ``stable_pass``      – every executed run passed.
* ``stable_fail``      – every executed run failed.
* ``newly_regressed``  – the test passed in every earlier executed run and
  failed in the most recent one.
* ``flaky``            – any other mix of passes and failures.

Skipped outcomes are not executed and do not affect pass rates or
classification; tests that were only ever skipped are counted in
``skipped_only`` and not listed.  Within one run, a test appearing several
times is failed if any occurrence failed, otherwise passed if any passed.

Pass rates and flakiness are exact :class:`fractions.Fraction` values;
``flakiness`` is the fraction of consecutive executed-run pairs whose outcome
changed.  ``duration_p95`` uses the nearest-rank method over the durations of
the executed runs.  Reports are sorted by flakiness, then failure count, then
identifier, so output is independent of dictionary or filesystem order.

``report_to_json`` and ``report_to_markdown`` render a report deterministically.
Error messages never echo document content.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})


@dataclass(frozen=True)
class CaseResult:
    """One ``<testcase>`` outcome from a single report."""

    identifier: str
    status: str
    duration_s: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated multi-run statistics and classification for one test."""

    identifier: str
    classification: str
    runs_seen: int
    executed_runs: int
    passed_runs: int
    failed_runs: int
    skipped_runs: int
    pass_rate: Fraction
    status_changes: int
    flakiness: Fraction
    duration_p95_s: float


@dataclass(frozen=True)
class FlakinessReport:
    """Classification of every executed test across ordered CI runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...] = field(default=())

    def counts(self) -> dict[str, int]:
        """Number of tests in each classification, all keys always present."""
        result = {name: 0 for name in CLASSIFICATIONS}
        for test in self.tests:
            result[test.classification] += 1
        return result


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("JUnit testcase has a non-numeric time attribute") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("JUnit testcase time must be finite and non-negative")
    return value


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


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into its test case outcomes, in document order.

    Empty or whitespace-only input yields no cases.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has a non-numeric/negative ``time``.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE or ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _case_from_element(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _run_status(occurrences: Iterable[str]) -> str | None:
    statuses = set(occurrences)
    if FAILED in statuses:
        return FAILED
    if PASSED in statuses:
        return PASSED
    if SKIPPED in statuses:
        return SKIPPED
    return None


def _nearest_rank_p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)  # ceil(0.95 * n) without floats
    return ordered[rank - 1]


def _classify(outcomes: Sequence[str]) -> str:
    if all(status == PASSED for status in outcomes):
        return STABLE_PASS
    if all(status == FAILED for status in outcomes):
        return STABLE_FAIL
    if (
        len(outcomes) >= 2
        and outcomes[-1] == FAILED
        and all(status == PASSED for status in outcomes[:-1])
    ):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Sequence[Sequence[CaseResult]]) -> FlakinessReport:
    """Classify tests across ``runs``, ordered oldest first.

    Each run is a sequence of :class:`CaseResult` (e.g. from
    :func:`parse_junit_xml`).  An empty ``runs`` sequence, or runs without any
    cases, yield a report with no tests.
    """
    per_test: dict[str, list[tuple[str, float]]] = {}
    per_test_runs: dict[str, int] = {}
    for run in runs:
        grouped: dict[str, list[CaseResult]] = {}
        for case in run:
            grouped.setdefault(case.identifier, []).append(case)
        for identifier, cases in grouped.items():
            status = _run_status(case.status for case in cases)
            per_test_runs[identifier] = per_test_runs.get(identifier, 0) + 1
            if status is None or status == SKIPPED:
                per_test.setdefault(identifier, []).append((SKIPPED, 0.0))
                continue
            durations = [case.duration_s for case in cases]
            per_test.setdefault(identifier, []).append((status, max(durations)))

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier in sorted(per_test):
        history = per_test[identifier]
        executed = [(s, d) for s, d in history if s != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        outcomes = [s for s, _ in executed]
        passed = outcomes.count(PASSED)
        failed = outcomes.count(FAILED)
        changes = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
        pairs = len(outcomes) - 1
        flakiness = Fraction(changes, pairs) if pairs else Fraction(0)
        tests.append(
            TestFlakiness(
                identifier=identifier,
                classification=_classify(outcomes),
                runs_seen=per_test_runs[identifier],
                executed_runs=len(outcomes),
                passed_runs=passed,
                failed_runs=failed,
                skipped_runs=len(history) - len(outcomes),
                pass_rate=Fraction(passed, len(outcomes)),
                status_changes=changes,
                flakiness=flakiness,
                duration_p95_s=_nearest_rank_p95([d for _, d in executed]),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness, -t.failed_runs, t.identifier))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def _fraction_str(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def report_to_dict(report: FlakinessReport) -> dict[str, Any]:
    """Return a JSON-serialisable dict for ``report``."""
    return {
        "run_count": report.run_count,
        "counts": report.counts(),
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "runs_seen": t.runs_seen,
                "executed_runs": t.executed_runs,
                "passed_runs": t.passed_runs,
                "failed_runs": t.failed_runs,
                "skipped_runs": t.skipped_runs,
                "pass_rate": _fraction_str(t.pass_rate),
                "pass_rate_value": float(t.pass_rate),
                "status_changes": t.status_changes,
                "flakiness": _fraction_str(t.flakiness),
                "flakiness_value": float(t.flakiness),
                "duration_p95_s": t.duration_p95_s,
            }
            for t in report.tests
        ],
    }


def report_to_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic JSON (sorted keys, trailing newline)."""
    return json.dumps(report_to_dict(report), sort_keys=True, indent=2) + "\n"


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def report_to_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table ranked by flakiness."""
    counts = report.counts()
    lines = [
        "# Flaky test triage",
        "",
        f"Runs analysed: {report.run_count}",
        "",
        "| Classification | Tests |",
        "| --- | ---: |",
    ]
    lines += [f"| {name} | {counts[name]} |" for name in CLASSIFICATIONS]
    lines += [
        "",
        "| Rank | Test | Classification | Flakiness | Failures | Executed | Pass rate | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_md_cell(t.identifier)} | {t.classification} "
            f"| {_fraction_str(t.flakiness)} | {t.failed_runs} | {t.executed_runs} "
            f"| {_fraction_str(t.pass_rate)} | {t.duration_p95_s:.3f} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped in every run (not classified):", ""]
        lines += [f"- {_md_cell(name)}" for name in report.skipped_only]
    return "\n".join(lines) + "\n"

