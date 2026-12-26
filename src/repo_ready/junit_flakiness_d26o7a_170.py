"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

:func:`parse_junit_xml` turns one JUnit XML report (``<testsuites>`` or a bare
``<testsuite>``) into a tuple of :class:`CaseResult` values, keeping the
duration of every ``<testcase>``.  Documents containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration anywhere are rejected before parsing (fail-closed),
so no entity is ever defined or expanded.

:func:`classify_runs` takes an *ordered* sequence of CI runs (each a sequence
of :class:`CaseResult`) and classifies every test as:

``stable_pass``
    every executed attempt passed;
``stable_fail``
    every executed attempt failed;
``newly_regressed``
    the test passed in every earlier executed attempt (at least one) and its
    latest executed attempt failed;
``flaky``
    any other mix of passes and failures.

Skipped attempts are excluded from pass rates and durations.  A test whose
attempts were all skipped (or that never executed) has no outcome to classify
and is listed separately in ``skipped_only``.

:func:`to_json` and :func:`to_markdown` render a :class:`FlakinessReport`
deterministically: the same inputs always produce byte-identical output.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_FAILURE_TAGS = frozenset({"failure", "error"})
_SKIPPED_TAGS = frozenset({"skipped"})
_UNSAFE_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class CaseResult:
    """One test attempt parsed from a JUnit report."""

    identifier: str
    status: str
    duration: float = 0.0


@dataclass(frozen=True)
class TestClassification:
    """Aggregated multi-run outcome for one test identifier."""

    identifier: str
    classification: str
    runs: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flip_count: int
    flakiness: float
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Result of :func:`classify_runs`."""

    run_count: int
    tests: tuple[TestClassification, ...]
    skipped_only: tuple[str, ...] = ()
    counts: Mapping[str, int] = field(default_factory=dict)


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _duration(raw: str | None, identifier: str) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"invalid time attribute on test {identifier!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time attribute on test {identifier!r}")
    return value


def _case(testcase: ET.Element) -> CaseResult:
    name = (testcase.get("name") or "").strip()
    classname = (testcase.get("classname") or "").strip()
    identifier = ".".join(part for part in (classname, name) if part) or "<unnamed>"
    child_tags = {_local_name(child.tag) for child in testcase}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif child_tags & _SKIPPED_TAGS:
        status = SKIPPED
    else:
        status = PASSED
    return CaseResult(
        identifier=identifier,
        status=status,
        duration=_duration(testcase.get("time"), identifier),
    )


def parse_junit_xml(xml_text: str) -> tuple[CaseResult, ...]:
    """Parse one JUnit XML report into per-test attempts in document order.

    Every ``<testcase>`` element is counted regardless of nesting; XML
    namespaces are ignored.  Empty or whitespace-only input yields ``()``.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the document contains a DOCTYPE or ENTITY declaration,
            is not well-formed, or has an invalid ``time`` attribute.  Messages
            never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        return ()
    if _UNSAFE_DECL_RE.search(text):
        raise ValueError("JUnit XML with DOCTYPE/ENTITY declarations is rejected")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed JUnit XML at line {line}, column {column}"
        ) from None
    return tuple(
        _case(element)
        for element in root.iter()
        if _local_name(element.tag) == "testcase"
    )


def _p95(durations: Sequence[float]) -> float:
    """Nearest-rank 95th percentile; ``0.0`` for an empty sequence."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[max(rank, 1) - 1]


def _classify_outcomes(statuses: Sequence[bool]) -> str:
    """Classify an ordered sequence of executed outcomes (True = passed)."""
    if all(statuses):
        return STABLE_PASS
    if not any(statuses):
        return STABLE_FAIL
    if not statuses[-1] and all(statuses[:-1]):
        return NEWLY_REGRESSED
    return FLAKY


def classify_runs(runs: Iterable[Iterable[CaseResult]]) -> FlakinessReport:
    """Aggregate ordered CI runs and classify each test.

    ``runs`` must be ordered oldest to newest.  Within one run a test that
    appears more than once contributes each attempt in order.
    """
    run_list = [list(run) for run in runs]
    history: dict[str, list[CaseResult]] = {}
    runs_seen: dict[str, int] = {}
    for run in run_list:
        for identifier in {case.identifier for case in run}:
            runs_seen[identifier] = runs_seen.get(identifier, 0) + 1
        for case in run:
            history.setdefault(case.identifier, []).append(case)

    tests: list[TestClassification] = []
    skipped_only: list[str] = []
    counts = {name: 0 for name in CLASSIFICATIONS}
    for identifier in sorted(history):
        attempts = history[identifier]
        executed = [c for c in attempts if c.status in (PASSED, FAILED)]
        if not executed:
            skipped_only.append(identifier)
            continue
        outcomes = [c.status == PASSED for c in executed]
        passed = sum(outcomes)
        failed = len(outcomes) - passed
        flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
        flakiness = flips / (len(outcomes) - 1) if len(outcomes) > 1 else 0.0
        classification = _classify_outcomes(outcomes)
        counts[classification] += 1
        tests.append(
            TestClassification(
                identifier=identifier,
                classification=classification,
                runs=runs_seen[identifier],
                executed=len(executed),
                passed=passed,
                failed=failed,
                skipped=len(attempts) - len(executed),
                pass_rate=passed / len(executed),
                flip_count=flips,
                flakiness=flakiness,
                duration_p95=_p95([c.duration for c in executed]),
            )
        )
    ranked = sorted(
        tests,
        key=lambda t: (-t.flakiness, -t.failed, t.identifier),
    )
    return FlakinessReport(
        run_count=len(run_list),
        tests=tuple(ranked),
        skipped_only=tuple(skipped_only),
        counts=counts,
    )


def to_dict(report: FlakinessReport) -> dict:
    """Return a JSON-serialisable dictionary for ``report``."""
    return {
        "run_count": report.run_count,
        "counts": {name: report.counts.get(name, 0) for name in CLASSIFICATIONS},
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "runs": t.runs,
                "executed": t.executed,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": t.pass_rate,
                "flip_count": t.flip_count,
                "flakiness": t.flakiness,
                "duration_p95": t.duration_p95,
            }
            for t in report.tests
        ],
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON (sorted keys, fixed indentation, trailing newline)."""
    return json.dumps(to_dict(report), sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table ranked by flakiness, then failure count."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Flakiness | Failures | Executed | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_cell(t.identifier)} | {t.classification} "
            f"| {t.pass_rate:.4f} | {t.flakiness:.4f} | {t.failed} "
            f"| {t.executed} | {t.duration_p95:.3f} |"
        )
    if report.skipped_only:
        lines += [
            "",
            "Skipped only (no executed outcome): "
            + ", ".join(_cell(s) for s in report.skipped_only),
        ]
    return "\n".join(lines) + "\n"
