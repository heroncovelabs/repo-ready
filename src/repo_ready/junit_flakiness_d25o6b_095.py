"""Classify flaky tests from an ordered series of JUnit XML reports.

Each CI run contributes one JUnit XML document (``<testsuites>`` or a bare
``<testsuite>``).  Runs are given oldest first.  Every test case seen in any
run is aggregated and classified as:

* ``stable_pass`` -- every executed run passed;
* ``stable_fail`` -- every executed run failed;
* ``newly_regressed`` -- one or more passing runs followed only by failing
  runs (a single pass-to-fail transition, ending in failure);
* ``flaky`` -- any other mix of passes and failures.

Skipped runs are excluded from classification and pass rates.  Tests that were
skipped in every run are not classified; they are listed separately.  When a
test case appears several times in one run (for example through retries) the
run counts as failed if any attempt failed, otherwise as passed if any attempt
passed, otherwise as skipped.

Pass rates are exact :class:`fractions.Fraction` values (rounded only when
rendered), and the duration p95 uses the nearest-rank method over the
durations of executed attempts, so it is always an observed value.

Documents are parsed with :mod:`xml.etree.ElementTree`.  Any document that
contains a ``<!DOCTYPE`` or ``<!ENTITY`` declaration, or that is not valid
UTF-8, is rejected before parsing so no entities are ever defined or expanded.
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

_FORBIDDEN_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_FAILURE_TAGS = frozenset({"failure", "error"})
_SUITE_TAGS = frozenset({"testsuites", "testsuite"})
_STATUS_SEVERITY = {SKIPPED: 0, PASSED: 1, FAILED: 2}


class JUnitFlakinessError(ValueError):
    """Raised when a JUnit XML document is unsafe or malformed."""


@dataclass(frozen=True)
class TestAttempt:
    """A single ``<testcase>`` element from one run."""

    __test__ = False  # not a pytest test class

    identifier: str
    status: str
    duration: float


@dataclass(frozen=True)
class TestFlakiness:
    """Aggregated outcome of one test across all runs."""

    __test__ = False  # not a pytest test class

    identifier: str
    classification: str
    outcomes: tuple[str, ...]
    passed: int
    failed: int
    skipped: int
    pass_rate: Fraction
    flip_rate: Fraction
    duration_p95: float


@dataclass(frozen=True)
class FlakinessReport:
    """Ranked classification of every executed test across ``run_count`` runs."""

    run_count: int
    tests: tuple[TestFlakiness, ...]
    skipped_only: tuple[str, ...]


def parse_junit_xml(document: str | bytes) -> list[TestAttempt]:
    """Parse one JUnit XML document into test attempts in report order."""
    if isinstance(document, bytes):
        try:
            document = document.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise JUnitFlakinessError("JUnit XML must be UTF-8 encoded") from exc
    if _FORBIDDEN_DECL_RE.search(document):
        raise JUnitFlakinessError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(document.lstrip("\N{ZERO WIDTH NO-BREAK SPACE}"))
    except ET.ParseError as exc:
        raise JUnitFlakinessError(f"invalid JUnit XML: {exc}") from None
    if root.tag not in _SUITE_TAGS:
        raise JUnitFlakinessError(f"unexpected root element <{root.tag}>")
    return [_parse_testcase(case) for case in root.iter("testcase")]


def _parse_testcase(case: ET.Element) -> TestAttempt:
    name = case.get("name", "").strip()
    if not name:
        raise JUnitFlakinessError("testcase without a name")
    classname = case.get("classname", "").strip()
    identifier = f"{classname}.{name}" if classname else name
    child_tags = {child.tag for child in case}
    if child_tags & _FAILURE_TAGS:
        status = FAILED
    elif SKIPPED in child_tags:
        status = SKIPPED
    else:
        status = PASSED
    return TestAttempt(identifier, status, _parse_duration(case.get("time")))


def _parse_duration(raw: str | None) -> float:
    if raw is None or not raw.strip():
        return 0.0
    try:
        duration = float(raw)
    except ValueError:
        raise JUnitFlakinessError(f"invalid testcase time {raw!r}") from None
    if not math.isfinite(duration) or duration < 0:
        raise JUnitFlakinessError(f"invalid testcase time {raw!r}")
    return duration


def analyze_runs(documents: Sequence[str | bytes]) -> FlakinessReport:
    """Aggregate JUnit XML documents, ordered oldest run first."""
    statuses: dict[str, list[str]] = {}
    durations: dict[str, list[float]] = {}
    for run_index, document in enumerate(documents):
        for attempt in parse_junit_xml(document):
            history = statuses.setdefault(attempt.identifier, [])
            # Pad runs in which the test did not appear at all.
            history.extend([SKIPPED] * (run_index + 1 - len(history)))
            if _STATUS_SEVERITY[attempt.status] > _STATUS_SEVERITY[history[-1]]:
                history[-1] = attempt.status
            if attempt.status != SKIPPED:
                durations.setdefault(attempt.identifier, []).append(
                    attempt.duration
                )

    tests: list[TestFlakiness] = []
    skipped_only: list[str] = []
    for identifier, history in statuses.items():
        history.extend([SKIPPED] * (len(documents) - len(history)))
        executed = [status for status in history if status != SKIPPED]
        if not executed:
            skipped_only.append(identifier)
            continue
        tests.append(
            _summarize(identifier, tuple(history), executed, durations[identifier])
        )

    tests.sort(key=lambda t: (-t.flip_rate, -t.failed, t.identifier))
    return FlakinessReport(len(documents), tuple(tests), tuple(sorted(skipped_only)))


def _summarize(
    identifier: str,
    outcomes: tuple[str, ...],
    executed: list[str],
    durations: list[float],
) -> TestFlakiness:
    passed = executed.count(PASSED)
    failed = executed.count(FAILED)
    flips = sum(1 for a, b in zip(executed, executed[1:]) if a != b)
    flip_rate = Fraction(flips, len(executed) - 1) if len(executed) > 1 else Fraction(0)
    return TestFlakiness(
        identifier=identifier,
        classification=_classify(executed, flips),
        outcomes=outcomes,
        passed=passed,
        failed=failed,
        skipped=len(outcomes) - len(executed),
        pass_rate=Fraction(passed, len(executed)),
        flip_rate=flip_rate,
        duration_p95=_p95(durations),
    )


def _classify(executed: list[str], flips: int) -> str:
    if flips == 0:
        return STABLE_PASS if executed[0] == PASSED else STABLE_FAIL
    if flips == 1 and executed[-1] == FAILED:
        return NEWLY_REGRESSED
    return FLAKY


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    rank = math.ceil(len(ordered) * 95 / 100)
    return ordered[rank - 1]


def report_to_dict(report: FlakinessReport) -> dict[str, object]:
    """Return a JSON-serializable view of ``report``."""
    return {
        "run_count": report.run_count,
        "skipped_only": list(report.skipped_only),
        "tests": [
            {
                "rank": rank,
                "id": test.identifier,
                "classification": test.classification,
                "outcomes": list(test.outcomes),
                "passed": test.passed,
                "failed": test.failed,
                "skipped": test.skipped,
                "pass_rate": round(float(test.pass_rate), 4),
                "flip_rate": round(float(test.flip_rate), 4),
                "duration_p95_s": round(test.duration_p95, 6),
            }
            for rank, test in enumerate(report.tests, start=1)
        ],
    }


def render_json(report: FlakinessReport) -> str:
    """Render ``report`` as deterministic, key-sorted JSON."""
    return json.dumps(report_to_dict(report), indent=2, sort_keys=True) + "\n"


def render_markdown(report: FlakinessReport) -> str:
    """Render ``report`` as a Markdown triage table, most flaky first."""
    lines = [
        f"# Flaky test triage ({report.run_count} runs)",
        "",
    ]
    if not report.tests:
        lines.append("No executed tests.")
    else:
        lines.append(
            "| Rank | Test | Classification | Pass rate | Passed | Failed "
            "| Skipped | Flip rate | p95 (s) |"
        )
        lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for rank, test in enumerate(report.tests, start=1):
            lines.append(
                f"| {rank} | `{_escape_cell(test.identifier)}` "
                f"| {test.classification} | {float(test.pass_rate):.2%} "
                f"| {test.passed} | {test.failed} | {test.skipped} "
                f"| {float(test.flip_rate):.2f} | {test.duration_p95:.3f} |"
            )
    if report.skipped_only:
        lines.extend(["", "Skipped in every run:", ""])
        lines.extend(f"- `{_escape_cell(name)}`" for name in report.skipped_only)
    return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")
