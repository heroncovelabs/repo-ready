"""Multi-run JUnit XML parsing and deterministic flaky-test classification.

Each CI run is one JUnit XML document (``<testsuites>`` or ``<testsuite>``
root).  :func:`parse_junit_xml` turns one document into a list of
:class:`CaseResult` values using :mod:`xml.etree.ElementTree`.  Documents that
contain a ``<!DOCTYPE`` or ``<!ENTITY`` declaration anywhere are rejected
before parsing (fail-closed), so no entity is ever defined or expanded.

:func:`analyze_runs` aggregates an *ordered* sequence of runs (oldest first)
and classifies every test identifier:

* ``stable_pass``      -- every executed run passed.
* ``stable_fail``      -- every executed run failed.
* ``newly_regressed``  -- the history is passes followed only by failures
  (at least one of each, no recovery afterwards).
* ``flaky``            -- any other history that mixes passes and failures,
  e.g. containing a fail-to-pass recovery.

Skipped outcomes are not executions: they are excluded from the pass rate and
from classification.  A test that was only ever skipped is reported in
``skipped_only`` instead.  Within one run, a test id that appears several
times is failed if any occurrence failed, otherwise passed if any occurrence
passed, otherwise skipped.

Pass rates are exact ``passed / executed`` ratios (``0.0`` when nothing ran).
``p95_duration_s`` is the linearly interpolated 95th percentile of all
recorded ``time`` values of the test across runs.  The flakiness score is the
number of outcome transitions between consecutive executed runs divided by
``executed - 1`` (``0.0`` for fewer than two executions).

Reports are ranked by flakiness (descending), then failure count (descending),
then identifier, and :func:`to_json` / :func:`to_markdown` render them with
sorted keys so that identical inputs always produce identical output.  Error
messages never echo the input document.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

STABLE_PASS = "stable_pass"
STABLE_FAIL = "stable_fail"
FLAKY = "flaky"
NEWLY_REGRESSED = "newly_regressed"
CLASSIFICATIONS = (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})


@dataclass(frozen=True)
class CaseResult:
    """Outcome of one ``<testcase>`` element in one run."""

    identifier: str
    status: str
    duration_s: float | None


@dataclass(frozen=True)
class TestHistory:
    """Aggregated multi-run history and classification for one test id."""

    identifier: str
    classification: str
    runs_seen: int
    executed: int
    passed: int
    failed: int
    skipped: int
    pass_rate: float
    flakiness: float
    p95_duration_s: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every test seen across the ordered runs."""

    run_count: int
    tests: tuple[TestHistory, ...]
    skipped_only: tuple[str, ...]

    def counts(self) -> dict[str, int]:
        """Number of tests in each classification (all keys always present)."""
        result = {name: 0 for name in CLASSIFICATIONS}
        for test in self.tests:
            result[test.classification] += 1
        return result


def _reject_forbidden_declarations(text: str) -> None:
    if _FORBIDDEN_DECL_RE.search(text):
        raise ValueError(
            "JUnit XML with a DOCTYPE or ENTITY declaration is not supported"
        )


def _parse_duration(raw: str | None) -> float | None:
    if raw is None or raw.strip() == "":
        return None
    try:
        seconds = float(raw)
    except ValueError:
        raise ValueError("testcase time must be a number") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("testcase time must be a finite non-negative number")
    return seconds


def parse_junit_xml(document: str | bytes) -> list[CaseResult]:
    """Parse one JUnit XML run into per-testcase outcomes in document order.

    Accepts ``<testsuites>`` or ``<testsuite>`` roots; an empty suite yields an
    empty list.  A testcase with a ``<failure>`` or ``<error>`` child is failed,
    one with a ``<skipped>`` child is skipped, and any other testcase passed.
    The identifier is ``classname.name`` (or ``name`` without a classname).

    Raises:
        ValueError: if the document is not valid UTF-8 text, declares a
            DOCTYPE or ENTITY, is not well-formed, has an unexpected root tag,
            or contains a testcase without a name or with an invalid ``time``.
    """
    if isinstance(document, bytes):
        try:
            text = document.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("JUnit XML must be UTF-8 encoded") from None
    elif isinstance(document, str):
        text = document
    else:
        raise ValueError("JUnit XML must be str or bytes")

    _reject_forbidden_declarations(text)
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        raise ValueError("JUnit XML is not well-formed") from None

    if root.tag not in ("testsuites", "testsuite"):
        raise ValueError("JUnit XML root must be testsuites or testsuite")

    results: list[CaseResult] = []
    for case in root.iter("testcase"):
        name = case.get("name", "")
        if not name:
            raise ValueError("testcase is missing a name")
        classname = case.get("classname", "")
        identifier = f"{classname}.{name}" if classname else name

        children = {child.tag for child in case}
        if children & _FAILURE_TAGS:
            status = FAILED
        elif "skipped" in children:
            status = SKIPPED
        else:
            status = PASSED
        results.append(
            CaseResult(identifier, status, _parse_duration(case.get("time")))
        )
    return results


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    """Linearly interpolated percentile of ``sorted_values`` (``0.0`` when empty)."""
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight


def classify_outcomes(outcomes: Sequence[str]) -> str:
    """Classify an ordered sequence of executed outcomes (``passed``/``failed``).

    Raises:
        ValueError: if ``outcomes`` is empty or contains another status.
    """
    if not outcomes:
        raise ValueError("at least one executed outcome is required")
    if any(status not in (PASSED, FAILED) for status in outcomes):
        raise ValueError("outcomes must be 'passed' or 'failed'")
    if all(status == PASSED for status in outcomes):
        return STABLE_PASS
    if all(status == FAILED for status in outcomes):
        return STABLE_FAIL
    # Passes followed only by failures: the test broke and never recovered.
    first_fail = outcomes.index(FAILED)
    if all(status == PASSED for status in outcomes[:first_fail]) and all(
        status == FAILED for status in outcomes[first_fail:]
    ):
        return NEWLY_REGRESSED
    return FLAKY


def _run_outcome(occurrences: Iterable[str]) -> str:
    statuses = set(occurrences)
    if FAILED in statuses:
        return FAILED
    if PASSED in statuses:
        return PASSED
    return SKIPPED


def analyze_runs(runs: Sequence[str | bytes]) -> FlakinessReport:
    """Aggregate ordered JUnit XML runs (oldest first) into a ranked report.

    Raises:
        ValueError: if any run document is invalid (see :func:`parse_junit_xml`).
    """
    # identifier -> list of (run_index, run_outcome, durations)
    per_test: dict[str, list[tuple[str, list[float]]]] = {}
    for document in runs:
        cases = parse_junit_xml(document)
        grouped: dict[str, list[CaseResult]] = {}
        for case in cases:
            grouped.setdefault(case.identifier, []).append(case)
        for identifier, occurrences in grouped.items():
            outcome = _run_outcome(c.status for c in occurrences)
            durations = [c.duration_s for c in occurrences if c.duration_s is not None]
            per_test.setdefault(identifier, []).append((outcome, durations))

    tests: list[TestHistory] = []
    skipped_only: list[str] = []
    for identifier in sorted(per_test):
        history = per_test[identifier]
        executed_outcomes = [o for o, _ in history if o != SKIPPED]
        if not executed_outcomes:
            skipped_only.append(identifier)
            continue
        executed = len(executed_outcomes)
        passed = executed_outcomes.count(PASSED)
        failed = executed - passed
        transitions = sum(
            1 for a, b in zip(executed_outcomes, executed_outcomes[1:]) if a != b
        )
        durations = sorted(d for _, ds in history for d in ds)
        tests.append(
            TestHistory(
                identifier=identifier,
                classification=classify_outcomes(executed_outcomes),
                runs_seen=len(history),
                executed=executed,
                passed=passed,
                failed=failed,
                skipped=len(history) - executed,
                pass_rate=passed / executed,
                flakiness=(transitions / (executed - 1)) if executed > 1 else 0.0,
                p95_duration_s=_percentile(durations, 0.95),
            )
        )

    tests.sort(key=lambda t: (-t.flakiness, -t.failed, t.identifier))
    return FlakinessReport(
        run_count=len(runs),
        tests=tuple(tests),
        skipped_only=tuple(skipped_only),
    )


def to_dict(report: FlakinessReport) -> dict:
    """Plain, JSON-ready representation of ``report`` in ranked order."""
    return {
        "run_count": report.run_count,
        "counts": report.counts(),
        "tests": [
            {
                "identifier": t.identifier,
                "classification": t.classification,
                "runs_seen": t.runs_seen,
                "executed": t.executed,
                "passed": t.passed,
                "failed": t.failed,
                "skipped": t.skipped,
                "pass_rate": t.pass_rate,
                "flakiness": t.flakiness,
                "p95_duration_s": t.p95_duration_s,
            }
            for t in report.tests
        ],
        "skipped_only": list(report.skipped_only),
    }


def to_json(report: FlakinessReport) -> str:
    """Deterministic JSON (sorted keys, two-space indent, trailing newline)."""
    return json.dumps(to_dict(report), sort_keys=True, indent=2) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: FlakinessReport) -> str:
    """Markdown triage table ranked by flakiness, then failure count."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
        "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped "
        "| Flakiness | p95 (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, t in enumerate(report.tests, start=1):
        lines.append(
            f"| {rank} | {_cell(t.identifier)} | {t.classification} "
            f"| {t.pass_rate:.4f} | {t.passed} | {t.failed} | {t.skipped} "
            f"| {t.flakiness:.4f} | {t.p95_duration_s:.4f} |"
        )
    if report.skipped_only:
        lines += ["", "Skipped only (not classified):", ""]
        lines += [f"- {_cell(name)}" for name in report.skipped_only]
    return "\n".join(lines) + "\n"
